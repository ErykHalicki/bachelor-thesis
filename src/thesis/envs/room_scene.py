"""The B601 at one end of a wooden table in a furnished room, a cube in front of it and a bowl of fruit.

    RIG="--rig configs/sim_scene/<scene>.yaml configs/embodiment/<robot>.yaml"   # config files with `views`
    python -m thesis.envs.room_scene $RIG                 # Nyx stills from the rig cameras and a beauty view
    python -m thesis.envs.room_scene $RIG --raster        # the rasterizer from the same cameras
    python -m thesis.envs.room_scene $RIG --spp 64 --out outputs/sim/room_hq
    python -m thesis.envs.room_scene $RIG --hdri MR_INT-003    # any .hdr under assets/, by name, or a path
    python -m thesis.envs.room_scene $RIG --video outputs/sim/room_pick.mp4 --view zed_left   # the scripted pick

The table top is z=0 and the arm stands at the origin, as on cube_scene's floor, so camera poses
and cube placements carry over unchanged. Props are Poly Haven's (CC0, assets/polyhaven). The room
itself is an HDRI panorama: Nyx cameras (`nyx=True`, the `nyx` extra and an RTX GPU) are lit and
backed by it. The rasterizer cannot read one, so it sees the panorama tone mapped onto a glowing
dome around the scene, under its own default lights.
"""

import argparse
import os
from pathlib import Path

import numpy as np

if "DISPLAY" not in os.environ:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import genesis as gs  # noqa: E402

from thesis.envs.b601 import B601, OPEN_DEG  # noqa: E402
from thesis.envs.cube_scene import CUBE, pick_and_lift, place_cube  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ASSETS = REPO / "assets/polyhaven"
HDRI = ASSETS / "hdri/photo_studio_loft_hall_4k.hdr"
# the rasterizer's sky dome sits inside its 20 m far plane; tone mapped panoramas are cached here
SKY_RADIUS = 15.0
SKY_CACHE = Path.home() / ".cache/thesis/sky"
# where an auto-exposed backdrop's median lands, 0..1 after tone mapping
SKY_MEDIAN = 0.5
TABLE_HEIGHT = 0.799
TABLE_TOP = (1.134, 0.706)
# the arm stands 35 cm from the table's centre towards its -x end
TABLE_CENTRE = (0.35, 0.0)
# a table_cover's height: the table mesh's visible top stands ~0.4 mm above z=0 and hides a sheet below it
COVER_Z = 0.001
# name: (position of the model's origin, collides)
PROPS = {
    "wooden_bowl_01": ((0.63, 0.12, 0.0), False),
    "food_apple_01": ((0.59, 0.14, 0.012), False),
    "lemon": ((0.68, 0.08, 0.065), False),
    "potted_plant_01": ((1.30, 0.75, -TABLE_HEIGHT), False),
}
SUN = {"type": "directional", "dir": (-0.6, 0.5, -0.6), "color": (1.0, 0.96, 0.9), "intensity": 1.5}
# A key light from the front three-quarters opposite the beauty camera (its direction mirrored in y)
KEY = {"type": "directional", "dir": (-0.88, -0.83, -0.49), "color": (1.0, 0.97, 0.93), "intensity": 5.0}
# A presentation camera, not part of the rig: three-quarters from the front, looking down. ACES tone mapped
BEAUTY = {"res": (1920, 1080), "fov": 38.0, "pos": (1.05, -0.85, 0.62), "lookat": (0.17, 0.02, 0.13), "tonemap": "aces"}
DEMO_CAMERA = {"res": (640, 480), "pos": (1.05, -0.95, 0.6), "lookat": (0.25, 0.0, 0.1), "fov": 40}


def _model(name, pos, collision):
    return gs.morphs.Mesh(file=str(ASSETS / f"models/{name}/{name}.gltf"), pos=pos, fixed=True, collision=collision)


def find_hdri(name) -> Path:
    """A path, or the .hdr under assets/ whose name starts with `name`."""
    if Path(name).exists():
        return Path(name)
    found = sorted((REPO / "assets").rglob(f"{name}*.hdr"))
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} HDRIs under assets/ start with {name!r}: {[f.name for f in found]}")
    return found[0]


def sky_dome(hdri, gain=1.0):
    """An inward-facing sphere glowing with the HDRI, tone mapped to 8 bits as Nyx's default
    camera profile does (Reinhard), for renderers that cannot use an environment map.
    `gain=None` exposes the panorama itself: its median luminance lands on SKY_MEDIAN."""
    import cv2
    import trimesh

    SKY_CACHE.mkdir(parents=True, exist_ok=True)
    exposure = "auto" if gain is None else f"{gain:g}"
    texture = SKY_CACHE / f"{hdri.stem}_{int(hdri.stat().st_mtime)}_gain{exposure}.png"
    if not texture.exists():
        hdr = cv2.imread(str(hdri), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
        hdr = cv2.resize(hdr, (4096, 2048), interpolation=cv2.INTER_AREA)
        if gain is None:
            # the linear value Reinhard and the 2.2 gamma take to SKY_MEDIAN
            mid = SKY_MEDIAN ** 2.2
            gain = mid / (1 - mid) / float(np.median(hdr.mean(-1)))
        hdr = gain * hdr
        cv2.imwrite(str(texture), np.clip(255 * (hdr / (1 + hdr)) ** (1 / 2.2), 0, 255).astype(np.uint8))
    dome = SKY_CACHE / f"dome_r{SKY_RADIUS:g}.obj"
    if not dome.exists():
        lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 129), np.linspace(0, np.pi, 65))
        verts = SKY_RADIUS * np.stack([np.sin(lat) * np.cos(lon), np.sin(lat) * np.sin(lon), np.cos(lat)], -1).reshape(-1, 3)
        # as Nyx lays a panorama out in Genesis' z-up world: its centre column faces -x, longitude runs clockwise
        uv = np.stack([0.5 - lon / (2 * np.pi), 1 - lat / np.pi], -1).reshape(-1, 2)
        i = np.arange(64 * 129).reshape(64, 129)[:, :-1].ravel()
        # wound to face the centre
        faces = np.concatenate([np.stack([i, i + 1, i + 129], -1), np.stack([i + 1, i + 130, i + 129], -1)])
        mesh = trimesh.Trimesh(verts, faces, visual=trimesh.visual.TextureVisuals(uv=uv), process=False)
        mesh.export(dome)
    # Black under the glow: Emission alone also takes its texture as base colour, and the lit dome then catches shadows
    surface = gs.surfaces.Rough(color=(0.0, 0.0, 0.0), emissive_texture=gs.textures.ImageTexture(image_path=str(texture)),
                                double_sided=True)
    return gs.morphs.Mesh(file=str(dome), fixed=True, collision=False), surface


def find_texture(name) -> Path:
    """A path, or the Poly Haven texture `name` fetched into assets/polyhaven/textures."""
    if Path(name).exists():
        return Path(name)
    path = ASSETS / f"textures/{name}_diff_1k.jpg"
    if not path.exists():
        raise FileNotFoundError(f"no {path}: fetch it with src/thesis/scripts/sim/fetch_polyhaven.py --textures {name}")
    return path


def table_cover(texture, z=COVER_Z):
    """A sheet lying on the table top, textured with the image `texture` (see find_texture), to
    change what the table looks like. Visual only: the cube rests on the slab beneath it. The
    image spans the table's length, unstretched, so the cover shows a strip of it across the width."""
    import trimesh

    SKY_CACHE.mkdir(parents=True, exist_ok=True)
    sheet = SKY_CACHE / f"table_cover_{TABLE_TOP[0]:g}x{TABLE_TOP[1]:g}.obj"
    if not sheet.exists():
        (hx, hy), v = np.array(TABLE_TOP) / 2, TABLE_TOP[1] / TABLE_TOP[0]
        verts = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]])
        uv = np.array([[0, 0], [1, 0], [1, v], [0, v]])
        mesh = trimesh.Trimesh(verts, [[0, 1, 2], [0, 2, 3]], visual=trimesh.visual.TextureVisuals(uv=uv), process=False)
        mesh.export(sheet)
    surface = gs.surfaces.Rough(diffuse_texture=gs.textures.ImageTexture(image_path=str(find_texture(texture))), roughness=0.7)
    return gs.morphs.Mesh(file=str(sheet), pos=(*TABLE_CENTRE, z), fixed=True, collision=False), surface


def _nyx():
    # the plugin sets Nyx up on import: making a Nyx asset before it segfaults
    from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions
    from gs_nyx import nyx_py_sdk as nps

    return nps, NyxCameraOptions


def _nyx_camera(scene, arm, kw, shared, spp, out_dir):
    nps, NyxCameraOptions = _nyx()
    kw = dict(kw)
    opts = {"res": kw.pop("res"), "fov": kw.pop("fov"), "near": kw.pop("near", 0.01), "spp": kw.pop("spp", spp), "denoise": True}
    if kw.pop("tonemap", None) == "aces":
        profile = nps.CameraProfileAsset()
        profile.set_fov_y(np.radians(opts["fov"]))
        profile.colorManagement.toneMapper = nps.EToneMapper.ACES_1_3
        path = Path(out_dir) / "aces_profile.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        nps.export_camera_profile_file(str(path.resolve()), profile)
        opts["camera_profile"] = str(path.resolve())
    if "mount" in kw:
        link, T = kw.pop("mount")
        opts |= {"entity_idx": arm.entity.idx, "link_idx_local": arm.entity.get_link(link).idx_local, "offset_T": T}
    return scene.add_sensor(NyxCameraOptions(**opts, **kw, **shared))


def build(cube_xy=(0.30, 0.0), viewer=False, dt=0.01, cameras=None, nyx=False, spp=16, out_dir="outputs/sim",
          hdri=HDRI, hdri_gain=1.0, extra=None, backend="gpu", sky=True):
    """Scene with the arm at home and the cube at `cube_xy` on the table; returns (scene, arm,
    cube, {name: camera}). `cameras` maps a name to `scene.add_camera` kwargs, plus optionally
    `mount: (link, 4x4 pose in the link's frame)`. With `nyx`, cameras are Nyx path tracers
    (`spp` samples per pixel, denoised; a camera's own `spp` overrides it) and `tonemap: "aces"`
    swaps a camera's tone mapper;
    read them with `grab`. `hdri` is the room (see find_hdri), `hdri_gain` scales its brightness.
    `extra(scene)` adds more entities before the build. `sky=False` leaves the rasterizer's
    backdrop out, for a caller that adds its own domes (sky_dome) in `extra`."""
    hdri = find_hdri(hdri)
    if not gs._initialized:
        gs.init(backend=getattr(gs, backend), logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=4),
        viewer_options=gs.options.ViewerOptions(camera_pos=DEMO_CAMERA["pos"], camera_lookat=DEMO_CAMERA["lookat"]),
        show_viewer=viewer,
    )
    scene.add_entity(_model("wooden_table_02", (*TABLE_CENTRE, -TABLE_HEIGHT), collision=False))
    # The table mesh's convex hull stands ~1 cm proud of its top, so a slab hidden 0.5 mm under
    # the visible top, inset 1 cm from its edges, carries what rests on it
    scene.add_entity(gs.morphs.Box(size=(TABLE_TOP[0] - 0.02, TABLE_TOP[1] - 0.02, 0.02), pos=(*TABLE_CENTRE, -0.0105), fixed=True))
    arm = B601(scene)
    cube = scene.add_entity(
        gs.morphs.Box(size=(CUBE,) * 3, pos=(*cube_xy, CUBE / 2)),
        material=gs.materials.Rigid(rho=625.0, friction=1.5),
        surface=gs.surfaces.Plastic(color=(0.85, 0.2, 0.2), roughness=0.35),
    )
    for name, (pos, collision) in PROPS.items():
        scene.add_entity(_model(name, pos, collision))
    if not nyx and sky:
        dome, surface = sky_dome(hdri, hdri_gain)
        scene.add_entity(dome, surface=surface)

    cams, mounts = {}, {}
    for i, (name, kw) in enumerate((cameras or {"demo": DEMO_CAMERA}).items()):
        if nyx:
            nps, _ = _nyx()
            # Nyx gathers lights and environment maps from every camera: give them to one
            shared = {}
            if i == 0:
                env = nps.EnvironmentMapAsset()
                env.texture, env.layout, env.multiplier = str(hdri), nps.EEnvMapLayout.LongLat, hdri_gain
                shared = {"env_maps": (env,), "lights": [SUN, KEY]}
            cams[name] = _nyx_camera(scene, arm, kw, shared, spp, out_dir)
        else:
            kw = dict(kw)
            kw.pop("tonemap", None)
            kw.pop("spp", None)
            if "mount" in kw:
                mounts[name] = kw.pop("mount")
            cams[name] = scene.add_camera(**kw, GUI=False)
    if extra is not None:
        extra(scene)
    scene.build()
    arm.configure()
    arm.reset()
    for name, (link, T) in mounts.items():
        cams[name].attach(arm.entity.get_link(link), T)
    return scene, arm, cube, cams


def grab(camera) -> np.ndarray:
    """The latest frame of a rasterizer or Nyx camera, HxWx3 uint8."""
    if hasattr(camera, "render"):
        if getattr(camera, "_attached_link", None) is not None:
            camera.move_to_attach()
        return np.asarray(camera.render(rgb=True)[0], dtype=np.uint8)
    w, h = camera._options.res
    return np.asarray(camera.read().rgb.cpu()).reshape(h, w, -1)[..., :3].astype(np.uint8)


def rig_cameras(*config_files) -> dict:
    """The `views` of the given config files (a scene's fixed cameras, a robot's mounted ones), as
    `build` cameras."""
    import yaml

    from thesis.envs.b601_genesis import _look_at

    cams = {}
    for path in config_files:
        for name, v in yaml.safe_load(Path(path).read_text())["views"].items():
            kw = {"res": (v["width"], v["height"]), "fov": v["fov"], "near": v.get("near", 0.01)}
            up = v.get("up", (0.0, 0.0, 1.0))
            if v.get("link"):
                kw["mount"] = (v["link"], _look_at(v["pos"], v["lookat"], up))
            else:
                kw |= {"pos": tuple(v["pos"]), "lookat": tuple(v["lookat"]), "up": tuple(up)}
            cams[name] = kw
    return cams


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rig", type=Path, nargs="+", required=True,
                        help="config files whose `views` are the rig's cameras: a scene's and a robot's")
    parser.add_argument("--raster", action="store_true", help="rasterizer instead of Nyx")
    parser.add_argument("--spp", type=int, default=16, help="Nyx samples per pixel (the beauty view takes 4x)")
    parser.add_argument("--no-beauty", action="store_true")
    parser.add_argument("--cube", type=float, nargs=2, default=(0.28, 0.03), metavar=("X", "Y"))
    parser.add_argument("--hdri", default=str(HDRI), help="a .hdr path, or the start of a file name under assets/")
    parser.add_argument("--hdri-gain", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("outputs/sim/room"))
    parser.add_argument("--video", type=Path, help="record the scripted pick-and-lift from --view to this mp4")
    parser.add_argument("--view", default="zed_left", help="a rig camera or beauty")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    # Nyx renders from the GPU; CPU physics leaves it to the renderer and is real time for one world
    gs.init(backend=gs.gpu if args.raster else gs.cpu, logging_level="warning")
    if args.video:
        return record_pick(args)
    cameras = rig_cameras(*args.rig)
    if not args.no_beauty:
        cameras["beauty"] = BEAUTY | {"spp": 4 * args.spp}
    scene, arm, cube, cams = build(cameras=cameras, nyx=not args.raster, spp=args.spp, out_dir=args.out,
                                   hdri=args.hdri, hdri_gain=args.hdri_gain)
    place_cube(cube, *args.cube, yaw=0.4)
    arm.reset(arm.solve_ik((*args.cube, CUBE / 2 + 0.08), 0.6 * OPEN_DEG))
    for _ in range(10):
        scene.step()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, cam in cams.items():
        Image.fromarray(grab(cam)).save(args.out / f"{name}.png")
    print(f"wrote {', '.join(cams)} to {args.out}/, cube at z={float(cube.get_pos()[2]):.4f}")


def record_pick(args):
    import av

    view = BEAUTY if args.view == "beauty" else rig_cameras(*args.rig)[args.view]
    dt = 0.01
    scene, arm, cube, cams = build(cube_xy=tuple(args.cube), cameras={args.view: view}, nyx=not args.raster, spp=args.spp,
                                   out_dir=args.video.parent, hdri=args.hdri, hdri_gain=args.hdri_gain)
    cam = cams[args.view]
    w, h = view["res"]
    args.video.parent.mkdir(parents=True, exist_ok=True)
    out = av.open(str(args.video), "w")
    stream = out.add_stream("libx264", rate=args.fps)
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    stream.options = {"crf": "18"}
    frames, steps = [0], [0]

    def on_step():
        steps[0] += 1
        # a frame whenever sim time passes the next frame time
        if steps[0] * dt >= frames[0] / args.fps:
            frames[0] += 1
            out.mux(stream.encode(av.VideoFrame.from_ndarray(grab(cam), format="rgb24")))

    lifted = pick_and_lift(scene, arm, cube, on_step=on_step)
    out.mux(stream.encode())
    out.close()
    print(f"lifted: {lifted}, {frames[0]} frames ({steps[0] * dt:.1f} s of sim) to {args.video}")


if __name__ == "__main__":
    main()
