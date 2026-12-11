"""A B601 and a cube on the floor, with a scripted top-down pick-and-lift.

    python -m thesis.envs.cube_scene                    # headless, writes a video
    python -m thesis.envs.cube_scene --viewer           # interactive window
    python -m thesis.envs.cube_scene --cube 0.28 0.05
"""

import argparse
import os
from pathlib import Path

import numpy as np

if "DISPLAY" not in os.environ:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import genesis as gs  # noqa: E402

from thesis.envs.b601 import B601, HOME, OPEN_DEG  # noqa: E402

CUBE = 0.04
DEMO_CAMERA = {"res": (640, 480), "pos": (0.95, -0.85, 0.65), "lookat": (0.15, 0.0, 0.2), "fov": 40}


def build(cube_xy=(0.30, 0.0), viewer=False, dt=0.01, cameras=None, extra=None, backend="gpu"):
    """Scene with the arm at home and the cube at `cube_xy`. `cameras` maps a name to
    `scene.add_camera` kwargs; `extra(scene)` adds more entities before the build. Returns
    (scene, arm, cube, {name: camera})."""
    if not gs._initialized:
        gs.init(backend=getattr(gs, backend), logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=4),
        viewer_options=gs.options.ViewerOptions(camera_pos=DEMO_CAMERA["pos"], camera_lookat=DEMO_CAMERA["lookat"]),
        show_viewer=viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    arm = B601(scene)
    cube = scene.add_entity(
        gs.morphs.Box(size=(CUBE,) * 3, pos=(*cube_xy, CUBE / 2)),
        material=gs.materials.Rigid(rho=625.0, friction=1.5),
        surface=gs.surfaces.Default(color=(0.85, 0.2, 0.2)),
    )
    cams = {name: scene.add_camera(**kw) for name, kw in (cameras or {"demo": DEMO_CAMERA}).items()}
    if extra is not None:
        extra(scene)
    scene.build()
    arm.configure()
    arm.reset()
    return scene, arm, cube, cams


def place_cube(cube, x, y, yaw=0.0):
    cube.set_qpos(np.array([x, y, CUBE / 2, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), zero_velocity=True)


def pick_and_lift(scene, arm, cube, on_step=None):
    """Scripted top-down grasp of the cube and a 15 cm lift; True if it came up. `on_step` is called after every step."""
    x, y, z = cube.get_pos().cpu().numpy()
    waypoints = [
        (HOME | {"gripper.pos": OPEN_DEG}, 0.5),
        (arm.solve_ik((x, y, z + 0.10), OPEN_DEG), 2.0),
        (arm.solve_ik((x, y, z - CUBE / 4), OPEN_DEG), 1.0),
        (arm.solve_ik((x, y, z - CUBE / 4), 0.0), 0.8),
        (arm.solve_ik((x, y, z + 0.15), 0.0), 1.5),
    ]
    start = HOME
    for goal, seconds in waypoints:
        n = round(seconds / scene.dt)
        for i in range(1, n + 1):
            w = 0.5 - 0.5 * np.cos(np.pi * i / n)
            arm.send_action({k: (1 - w) * start[k] + w * goal[k] for k in start})
            scene.step()
            if on_step:
                on_step()
        start = goal
    for _ in range(50):
        scene.step()
        if on_step:
            on_step()
    return cube.get_pos().cpu().numpy()[2] > z + 0.075


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cube", type=float, nargs=2, default=(0.30, 0.0), metavar=("X", "Y"))
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--video", type=Path, default=Path("outputs/sim/b601_cube_pick.mp4"))
    args = parser.parse_args()

    scene, arm, cube, cams = build(args.cube, args.viewer)
    args.video.parent.mkdir(parents=True, exist_ok=True)
    cams["demo"].start_recording(save_to_filename=str(args.video), fps=50)
    lifted = pick_and_lift(scene, arm, cube)
    cams["demo"].stop_recording()
    print(f"lifted: {lifted}, cube at {np.round(cube.get_pos().cpu().numpy(), 3)}, video: {args.video}")
    print({k: round(v, 2) for k, v in arm.get_observation().items()})


if __name__ == "__main__":
    main()
