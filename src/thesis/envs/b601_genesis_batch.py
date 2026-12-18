"""Many Genesis B601 rooms stepped and rendered together on the GPU, for collecting scripted
episodes at scale (experiments/eval/genesis_batch.py).

The same world as `b601_genesis` with `scene.world: room` and `scene.task: place`: the arm on
the wooden table, the red cube, the green square, the props, an HDRI backdrop and a table top.
Physics runs as one Genesis scene of `n_envs` environments, and the cameras render through
Genesis' batch renderer (Madrona's rasterizer), every camera of every environment in one pass.
Each environment resets on its own, so episodes of different lengths run side by side.

Observations, actions and units are the single-scene robot's (`.pos`, `.torq`, `.vel` per
motor; one image per camera under the rig's names), so a dataset recorded from here has the
keys and shapes of one recorded from `b601_genesis`. What differs:

- Lighting. The batch rasterizer has no emissive surfaces and no environment light: a lamp
  above the table and a spot light with a shadow light the scene, so shading differs from the
  single scene's rasterizer.
- The backdrop. The rasterizer cannot draw the glowing sky dome either, so it is drawn here:
  every pixel that hits nothing looks the panorama up where its ray meets the dome's sphere,
  which is what the single scene's dome shows there. Each reset draws an environment's
  backdrop anew, as the single scene deals one per episode.
- The fruit bowl moves: each reset puts it, with its fruit, somewhere new on the table's
  far half, turned any way. The single scene keeps it in one place.
- Table tops are per environment, not per episode: the renderer gives environment i the top
  table_textures[i % len(table_textures)].
- The batch renderer draws every camera at one resolution: the largest configured one. A
  camera configured smaller is rendered there and resized, keeping its vertical field of view.
"""

import numpy as np

from thesis.envs.b601 import HOME, M_PER_DEG, MOTORS, TRAVEL_M, B601
from thesis.envs.b601_genesis import COLORS, JOINT_LIMITS, MARKER_Z, RELEASE_GAP, B601GenesisConfig, _look_at
from thesis.envs.cube_scene import CUBE

# The batch renderer shades in linear light and writes sRGB bytes without clamping: a surface
# lit past 1 wraps around (a red face turns teal). The lights sum to under 1 everywhere: the
# lamp, the key at its brightest (~0.45 of its intensity at the table) and the shader's 0.05 ambient.
# A lamp above the table, far inside the dome, lights the dome's inside evenly (its normals face it)
LAMP = {"pos": (0.35, 0.0, 1.5), "dir": (0.0, 0.0, -1.0), "color": (1.0, 1.0, 1.0), "intensity": 0.85,
        "directional": False, "castshadow": False, "attenuation": 0.0}
# A spot light from the front three-quarters, falling off before the dome, casts the shadows
KEY = {"pos": (1.3, -1.0, 1.6), "dir": (-0.88, -0.83, -0.49), "color": (1.0, 0.97, 0.93), "intensity": 0.2,
       "directional": False, "castshadow": True, "cutoff": 60.0, "attenuation": 0.3}
TABLE_OWN = "wooden_table_02"
# the fruit bowl (first) and the fruit in it, moved together each episode. The bowl is 31 cm
# across, and the arm at home fills the table beside and behind its base, so its centre is
# drawn from the table's far half: past the square's region (x <= 0.37) by the bowl's radius,
# and inside the table's edges by it. The ZED looks down past it; the wrist camera sees it.
BOWL = ("wooden_bowl_01", "food_apple_01", "lemon")
BOWL_X = (0.53, 0.76)
BOWL_Y = (-0.19, 0.19)
# the single scene's rasterizer draws the sky dome's glow at ~0.7 of the panorama (measured
# against it from the same camera); the backdrop drawn here is scaled to match
BACKDROP_GAIN = 0.7


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linearize_flat_colors(scene):
    """The batch renderer reads a flat colour as linear light, then encodes its output to sRGB;
    the URDF's colours and ours are sRGB values, as images are. Without this every flat colour
    comes out lifted and washed out (black reads mid grey). Textures are decoded from sRGB by
    the renderer itself and are left alone."""
    from genesis.options.textures import ColorTexture

    done = set()
    for entity in scene.entities:
        for vgeom in getattr(entity, "vgeoms", ()):
            surface = vgeom.vmesh.surface
            for name in ("diffuse_texture", "texture"):
                tex = getattr(surface, name, None)
                if isinstance(tex, ColorTexture) and id(tex) not in done:
                    done.add(id(tex))
                    rgb = [_srgb_to_linear(float(c)) for c in tex.color[:3]]
                    tex.color = (*rgb, *tex.color[3:])


class B601GenesisBatch:
    """`n_envs` B601 rooms. Arrays are batched on their first axis, one row per environment."""

    def __init__(self, config: B601GenesisConfig, n_envs: int, seed: int | None = None):
        sc = config.scene
        if sc.world != "room" or sc.task != "place":
            raise ValueError("the batched sim has the room and the place task only: scene.world=room, scene.task=place")
        self.config, self.n = config, int(n_envs)
        self.rng = np.random.default_rng(seed)
        self.scene = None
        views = config.all_views
        self.render_res = max(((v.width, v.height) for v in views.values()), key=lambda r: r[0] * r[1])

    @property
    def observation_features(self) -> dict:
        motors = {f"{m}.{k}": float for k in ("pos", "torq", "vel") for m in MOTORS}
        return motors | {name: (v.height, v.width, 3) for name, v in self.config.all_views.items()}

    @property
    def action_features(self) -> dict:
        return {f"{m}.pos": float for m in MOTORS}

    privileged_features = {
        "privileged.cube_pose": {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
        "privileged.place_target": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    }

    def connect(self):
        import genesis as gs

        from thesis.envs import room_scene as rs

        c, sc = self.config, self.config.scene
        if not gs._initialized:
            gs.init(backend=gs.gpu, logging_level="warning")
        dt = 1.0 / (c.fps * c.steps_per_action)
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt, substeps=4), show_viewer=False,
                         renderer=gs.renderers.BatchRenderer(use_rasterizer=True))
        scene.add_entity(rs._model(TABLE_OWN, (*rs.TABLE_CENTRE, -rs.TABLE_HEIGHT), collision=False))
        scene.add_entity(gs.morphs.Box(size=(rs.TABLE_TOP[0] - 0.02, rs.TABLE_TOP[1] - 0.02, 0.02),
                                       pos=(*rs.TABLE_CENTRE, -0.0105), fixed=True))
        self.arm = B601(scene)
        self.cube = scene.add_entity(
            gs.morphs.Box(size=(CUBE,) * 3, pos=(0.3, 0.0, CUBE / 2)),
            material=gs.materials.Rigid(rho=625.0, friction=1.5),
            surface=gs.surfaces.Plastic(color=COLORS["red"], roughness=0.35))
        # the bowl and its fruit move as one, to a new spot every episode; the plant stays on the floor
        self.bowl = {}
        for name, (pos, collision) in rs.PROPS.items():
            if name in BOWL:
                self.bowl[name] = scene.add_entity(
                    gs.morphs.Mesh(file=str(rs.ASSETS / f"models/{name}/{name}.gltf"), pos=pos, collision=False),
                    material=gs.materials.Rigid(gravity_compensation=1.0))
            else:
                scene.add_entity(rs._model(name, pos, collision))
        # a free body held up against gravity, so each environment can put it somewhere else
        self.marker = scene.add_entity(
            gs.morphs.Box(size=(0.06, 0.06, 0.001), pos=(0.3, 0.15, MARKER_Z), collision=False),
            material=gs.materials.Rigid(gravity_compensation=1.0),
            surface=gs.surfaces.Rough(color=(0.25, 0.65, 0.3)))
        hdris = list(sc.hdris) or [rs.HDRI.stem]
        self._load_skies([rs.sky_dome(rs.find_hdri(h), None)[1].emissive_texture.image_path for h in hdris])
        tables = list(sc.table_textures) or [""]
        own = next((rs.ASSETS / f"models/{TABLE_OWN}/textures").glob("*diff*"))
        images = [str(own) if not t else str(rs.find_texture(t)) for t in tables]
        sheet, _ = rs.table_cover("plywood")
        scene.add_entity(sheet, surface=gs.surfaces.Rough(
            roughness=0.7, diffuse_texture=gs.textures.BatchTexture.from_images(image_paths=images)))
        self.hdris, self.tables = hdris, tables
        self.sky = np.zeros(self.n, dtype=int)
        res = self.render_res
        self.cams = {}
        for name, v in c.all_views.items():
            # the render height keeps this camera's vertical field of view
            kw = {"res": res, "fov": v.fov, "near": v.near, "GUI": False}
            if not v.link:
                kw |= {"pos": v.pos, "lookat": v.lookat, "up": v.up}
            self.cams[name] = scene.add_camera(**kw)
        for light in (LAMP, KEY):
            scene.add_light(**light)
        _linearize_flat_colors(scene)
        scene.build(n_envs=self.n)
        self.arm.configure()
        for name, v in c.views.items():
            self.cams[name].attach(self.arm.entity.get_link(v.link), _look_at(v.pos, v.lookat, v.up))
        self.scene, self.gs = scene, gs
        self.lo = np.array([JOINT_LIMITS[m][0] for m in MOTORS])
        self.hi = np.array([JOINT_LIMITS[m][1] for m in MOTORS])
        self.goal = np.zeros((self.n, len(MOTORS)))
        self.smoothed = np.zeros((self.n, len(MOTORS)))
        self.target = np.zeros((self.n, 3))
        self.reset(np.arange(self.n))

    def scene_of(self, env: int) -> dict:
        """The backdrop and table top environment `env` shows."""
        return {"hdri": self.hdris[self.sky[env]], "table": self.tables[env % len(self.tables)] or TABLE_OWN}

    def _targets(self, deg):
        """(k, 7) motor degrees -> (k, 8) joint targets: radians, and the two fingers' travel."""
        travel = np.clip(deg[:, 6] * M_PER_DEG, 0, TRAVEL_M)
        return np.concatenate([np.radians(deg[:, :6]), travel[:, None], -travel[:, None]], 1)

    def _tensor(self, x):
        import torch

        return torch.as_tensor(np.asarray(x), dtype=self.gs.tc_float, device=self.gs.device)

    def reset(self, envs):
        """Put environments `envs` back: the arm home, the cube and the square drawn anew, as
        b601_genesis draws a place scene."""
        envs = np.asarray(envs, dtype=int)
        if not len(envs):
            return
        sc, k = self.config.scene, len(envs)
        home = np.tile([HOME[f"{m}.pos"] for m in MOTORS], (k, 1))
        q = self._tensor(self._targets(home))
        idx = self._tensor(envs).long()
        self.arm.entity.set_dofs_position(q, self.arm.dofs, zero_velocity=True, envs_idx=idx)
        self.arm.entity.control_dofs_position(q, self.arm.dofs, envs_idx=idx)
        cubes, targets = np.zeros((k, 2)), np.zeros((k, 2))
        for i in range(k):
            cubes[i] = [self.rng.uniform(*sc.cube_x), self.rng.uniform(*sc.cube_y)]
            while True:
                t = np.array([self.rng.uniform(*sc.place_x), self.rng.uniform(*sc.place_y)])
                if np.linalg.norm(t - cubes[i]) >= sc.place_clearance:
                    break
            targets[i] = t
        yaw = self.rng.uniform(-np.pi, np.pi, k)
        qpos = np.column_stack([cubes, np.full(k, CUBE / 2), np.cos(yaw / 2), np.zeros(k), np.zeros(k), np.sin(yaw / 2)])
        self.cube.set_qpos(self._tensor(qpos), envs_idx=idx, zero_velocity=True)
        self.marker.set_pos(self._tensor(np.column_stack([targets, np.full(k, MARKER_Z)])), envs_idx=idx, zero_velocity=True)
        self.target[envs] = np.column_stack([targets, np.full(k, CUBE / 2)])
        self.sky[envs] = self.rng.integers(len(self.hdris), size=k)
        self._place_bowl(envs, idx)
        self.goal[envs] = self.smoothed[envs] = home

    def _place_bowl(self, envs, idx):
        """The fruit bowl somewhere new in BOWL_X x BOWL_Y, turned any way, with its fruit
        where they lie in it. It never collides, so it stays clear of where the cube and the
        square can be and of the arm's reach to them."""
        from thesis.envs import room_scene as rs

        k = len(envs)
        centre = np.column_stack([self.rng.uniform(*BOWL_X, k), self.rng.uniform(*BOWL_Y, k)])
        yaw = self.rng.uniform(-np.pi, np.pi, k)
        c, s_ = np.cos(yaw), np.sin(yaw)
        quat = np.column_stack([np.cos(yaw / 2), np.zeros(k), np.zeros(k), np.sin(yaw / 2)])
        origin = np.array(rs.PROPS[BOWL[0]][0])
        for name, entity in self.bowl.items():
            off = np.array(rs.PROPS[name][0]) - origin
            xy = centre + np.column_stack([c * off[0] - s_ * off[1], s_ * off[0] + c * off[1]])
            pos = np.column_stack([xy, np.full(k, origin[2] + off[2])])
            entity.set_pos(self._tensor(pos), envs_idx=idx, zero_velocity=True)
            entity.set_quat(self._tensor(quat), envs_idx=idx, zero_velocity=True)

    def step(self, action):
        """Advance every environment by 1/fps toward `action` (n, 7) motor degrees, through the
        follower's smoothing, as b601_genesis's send_action does."""
        self.goal = np.clip(np.asarray(action, dtype=float), self.lo, self.hi)
        alpha = min(1.0, self.scene.dt / self.config.smoothing_time_constant_s)
        for _ in range(self.config.steps_per_action):
            self.smoothed = self.smoothed + alpha * (self.goal - self.smoothed)
            self.arm.entity.control_dofs_position(self._tensor(self._targets(self.smoothed)), self.arm.dofs)
            self.scene.step()
        return self.goal

    def state(self) -> np.ndarray:
        """(n, 21): every motor's .pos, then .torq, then .vel, in observation_features' order."""
        from lerobot.robots.rebot_b601_follower.gravity_model import gravity_torque

        ent, dofs = self.arm.entity, self.arm.dofs
        q = ent.get_dofs_position(dofs).cpu().numpy()
        v = ent.get_dofs_velocity(dofs).cpu().numpy()
        f = ent.get_dofs_control_force(dofs)
        f = np.zeros_like(q) if f is None else f.cpu().numpy()
        pos = np.column_stack([np.degrees(q[:, :6]), q[:, 6] / M_PER_DEG])
        vel = np.column_stack([np.degrees(v[:, :6]), v[:, 6] / M_PER_DEG])
        grav = np.stack([gravity_torque(row) for row in q[:, :6]])
        torq = np.column_stack([f[:, :6] + grav, (f[:, 6] - f[:, 7]) * M_PER_DEG / np.radians(1)])
        return np.concatenate([pos, torq, vel], 1)

    def render(self) -> dict:
        """{camera: (n, H, W, 3) uint8 torch tensor on the GPU}, at each camera's configured size."""
        import torch
        import torch.nn.functional as F

        for name, v in self.config.views.items():
            self.cams[name].move_to_attach()
        out = {}
        sky = torch.as_tensor(self.sky, device=self.gs.device)
        for name, v in self.config.all_views.items():
            cam = self.cams[name]
            rgb, depth = cam.render(rgb=True, depth=True)[:2]
            img = self._backdrop(cam, torch.as_tensor(rgb)[..., :3], torch.as_tensor(depth), sky)
            if (v.width, v.height) != self.render_res:
                img = F.interpolate(img.permute(0, 3, 1, 2).float(), size=(v.height, v.width), mode="bilinear",
                                    antialias=True, align_corners=False).round().clamp(0, 255).byte().permute(0, 2, 3, 1)
            out[name] = img.contiguous()
        return out

    def _load_skies(self, paths):
        """The tone-mapped panoramas the single scene's domes show, on the GPU."""
        import cv2
        import genesis as gs
        import torch

        images = [cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (2048, 1024), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                  for p in paths]
        self.skies = torch.as_tensor(np.round(BACKDROP_GAIN * np.stack(images)).astype(np.uint8), device=gs.device)
        self._rays = {}

    def _backdrop(self, cam, rgb, depth, sky):
        """`rgb` (n, H, W, 3) with every pixel that hit nothing filled from the panorama: the
        ray from the camera meets the dome's sphere (room_scene.SKY_RADIUS, about the origin),
        and that point's longitude and latitude pick the pixel, laid out as sky_dome lays it."""
        import torch

        from thesis.envs.room_scene import SKY_RADIUS

        n, h, w = rgb.shape[:3]
        if cam not in self._rays:
            # pixel rays in the camera's frame: OpenGL, looking down -z with y up
            f = 0.5 * h / np.tan(np.radians(cam.fov) / 2)
            v, u = torch.meshgrid(torch.arange(h, device=rgb.device) + 0.5, torch.arange(w, device=rgb.device) + 0.5,
                                  indexing="ij")
            d = torch.stack([(u - w / 2) / f, -(v - h / 2) / f, -torch.ones_like(u)], -1)
            self._rays[cam] = d / d.norm(dim=-1, keepdim=True)
        T = torch.as_tensor(cam.get_transform(), dtype=torch.float32, device=rgb.device).reshape(-1, 4, 4).expand(n, 4, 4)
        d = torch.einsum("nij,hwj->nhwi", T[:, :3, :3], self._rays[cam])
        o = T[:, None, None, :3, 3]
        b = (o * d).sum(-1)
        t = -b + torch.sqrt(b * b - (o * o).sum(-1) + SKY_RADIUS ** 2)
        p = (o + t[..., None] * d) / SKY_RADIUS
        lon = torch.atan2(p[..., 1], p[..., 0])
        lat = torch.arccos(p[..., 2].clamp(-1, 1))
        H, W = self.skies.shape[1:3]
        x = ((0.5 - lon / (2 * np.pi)) % 1.0) * W - 0.5
        y = lat / np.pi * H - 0.5
        x0, y0 = x.floor(), y.floor()
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        flat = self.skies.reshape(-1, 3).float()
        base = sky.reshape(-1, 1, 1) * (H * W)

        def at(yy, xx):
            yy = yy.long().clamp(0, H - 1)
            xx = xx.long() % W
            return flat[base + yy * W + xx]

        back = (at(y0, x0) * (1 - fx) * (1 - fy) + at(y0, x0 + 1) * fx * (1 - fy)
                + at(y0 + 1, x0) * (1 - fx) * fy + at(y0 + 1, x0 + 1) * fx * fy)
        empty = ~((depth > 0) & torch.isfinite(depth) & (depth < 0.99 * cam.far))
        return torch.where(empty[..., None], back.round().clamp(0, 255).to(torch.uint8), rgb)

    def privileged(self) -> dict:
        pose = np.concatenate([self.cube.get_pos().cpu().numpy(), self.cube.get_quat().cpu().numpy()], 1)
        return {"privileged.cube_pose": pose.astype(np.float32), "privileged.place_target": self.target.astype(np.float32)}

    def task_success(self) -> np.ndarray:
        """(n,) bool: the cube rests on the square and the gripper has let go of it."""
        cube = self.cube.get_pos().cpu().numpy()
        tcp = self.arm.tcp.get_pos().cpu().numpy()
        fingers = self.arm.entity.get_dofs_position(self.arm.dofs).cpu().numpy()[:, 6:8]
        released = (tcp[:, 2] > cube[:, 2] + 0.03) | (fingers[:, 0] - fingers[:, 1] > CUBE + RELEASE_GAP)
        near = np.linalg.norm(cube[:, :2] - self.target[:, :2], axis=1) < self.config.scene.place_tolerance
        return near & (cube[:, 2] < 0.75 * CUBE) & released

    def disconnect(self):
        self.scene = None
