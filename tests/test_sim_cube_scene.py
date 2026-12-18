import numpy as np
import pytest

pytest.importorskip("genesis")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("Genesis scene tests need a GPU", allow_module_level=True)


def sim_robot(width, height, stereo=False):
    """A Genesis B601 on the bare floor: a camera in front of the arm looking down at it
    (and its stereo partner 63 mm to the side), and one on the gripper."""
    def front(y):
        return {"width": width, "height": height, "fov": 54.2,
                "pos": [0.8, y, 0.5], "lookat": [0.2, y, 0.15]}

    views = {"zed_left": front(-0.0315)} | ({"zed_right": front(0.0315)} if stereo else {})
    return {
        "type": "b601_genesis", "id": "b601_genesis", "fps": 30, "steps_per_action": 3,
        "views": {"wrist_cam": {"width": width, "height": height, "fov": 28.6, "link": "end_link",
                                "pos": [-0.1088, 0.001, 0.0717], "lookat": [-0.0644, 0.001, 0.0486],
                                "up": [0.462, 0.0, 0.887]}},
        "scene": {"views": views, "cube_x": [0.22, 0.34], "cube_y": [-0.1, 0.1], "seed": None,
                  "viewer": False},
    }


def test_b601_picks_and_lifts_cube():
    from thesis.envs.cube_scene import build, pick_and_lift

    scene, arm, cube, _ = build()
    assert pick_and_lift(scene, arm, cube)
    assert abs(arm.get_observation()["gripper.pos"]) > 50


def test_sim_robot_is_a_drop_in_for_eval():
    """A robot config decodes through the eval's path into a lerobot Robot that takes
    actions, renders every view, and re-places the cube on go_home."""
    from lerobot.robots.utils import make_robot_from_config

    from thesis.envs.robots import decode_robot_config as _decode_robot_config
    from thesis.envs.b601 import HOME, OPEN_DEG

    robot = make_robot_from_config(_decode_robot_config(sim_robot(640, 360, stereo=True)))
    robot.connect()

    obs = robot.get_observation()
    assert set(robot.observation_features) == set(obs)
    for name, shape in robot.observation_features.items():
        if isinstance(shape, tuple):
            assert obs[name].shape == shape and obs[name].std() > 0
    cube_before = robot.cube.get_pos().cpu().numpy()

    target = HOME | {"shoulder_lift.pos": -60.0, "elbow_flex.pos": -60.0, "gripper.pos": OPEN_DEG}
    for _ in range(60):
        robot.get_observation()
        robot.send_action(target)
    obs = robot.get_observation()
    assert abs(obs["shoulder_lift.pos"] + 60) < 3 and abs(obs["gripper.pos"] - OPEN_DEG) < 15
    assert abs(obs["shoulder_lift.torq"]) > 0.1

    robot.go_home()
    obs = robot.get_observation()
    assert abs(obs["shoulder_lift.pos"]) < 1e-3
    assert not np.allclose(robot.cube.get_pos().cpu().numpy(), cube_before)
    robot.disconnect()


def test_room_scene_rests_cube_on_table_top():
    """The room's table top is z=0, as the floor is in the cube scene."""
    from thesis.envs.cube_scene import CUBE, place_cube
    from thesis.envs.room_scene import build, grab

    scene, arm, cube, cams = build()
    place_cube(cube, 0.28, 0.03, 0.4)
    for _ in range(30):
        scene.step()
    assert abs(float(cube.get_pos()[2]) - CUBE / 2) < 1e-3
    assert grab(cams["demo"]).std() > 0


def test_the_expert_ends_where_the_goal_image_shows():
    """A solved episode ends in the scene the goal image B601Genesis rendered at its reset:
    the cube on the target, the arm at home. That is what lets a goal-image policy trained
    on these demos read the goal it is given. The image differs from the first frame only
    where the cube is (a few hundred pixels at 224x126)."""
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.utils.feature_utils import build_dataset_frame

    from thesis.envs.robots import decode_robot_config, observation_features, privileged_frame, sensor_features
    from thesis.envs.scripted import B601PickPlace

    cfg = sim_robot(224, 126)
    cfg["scene"]["seed"] = 3
    robot = make_robot_from_config(decode_robot_config(cfg))
    robot.connect()
    names = [f"{m}.pos" for m in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw",
                                  "wrist_roll", "gripper")]
    expert = B601PickPlace(observation_features(robot), names, 30)
    sensors = sensor_features(robot)
    first = None
    for _ in range(450):
        frame = build_dataset_frame(sensors, robot.get_observation(), "observation")
        frame |= privileged_frame(robot, expert.requires | {"privileged.goal_image.zed_left"})
        first = first or dict(frame)
        action = expert.step(frame)
        if expert.done:
            break
        robot.send_action(dict(zip(names, action)))
    assert expert.done and robot.task_success()
    assert np.abs(frame["observation.state"][:7]).max() < 3.0
    goal = first["privileged.goal_image.zed_left"].astype(float).mean(-1)
    moved = np.abs(first["observation.images.zed_left"].astype(float).mean(-1) - goal) > 30
    assert 20 < moved.sum() < 0.02 * moved.size
    robot.disconnect()
