"""The camera geometry the agent harness hands the model: the simulated stereo pair, camera-frame
points, intrinsics, and for a calibrated camera (agent.camera_poses) its pose, base-frame points,
projection and pixel rays."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from thesis.experiments.agent.api import EXECUTE_CODE_SCHEMA, SYSTEM_PROMPT
from thesis.experiments.agent.arm import Arm, to_rgb
from thesis.experiments.agent.server import Harness
from thesis.utils.stereo import Stereo

W, H, FOV, BASELINE = 672, 376, 54.2, 0.063


class FakeChain:
    keys = ["a.pos"]

    def limits(self):
        return np.array([[-180.0, 180.0]])


class FakeController:
    fps = 30.0

    def __init__(self, obs):
        self.obs = obs

    def latest_observation(self):
        return self.obs, 0


class FakeStereo:
    def __init__(self, points):
        self.points = points

    def compute(self, left, right):
        return self.points[..., 2], self.points


def intrinsics():
    f = (H / 2) / np.tan(np.radians(FOV) / 2)
    return np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])


def make_arm(known, stereo=None, poses=None, distortion=None):
    image = np.zeros((H, W, 3), np.uint8)
    obs = {"a.pos": 0.0, "zed_left": image, "zed_right": image, "wrist_cam": image}
    return Arm(FakeController(obs), FakeChain(), {}, ["zed_left", "wrist_cam"], {"camera_poses": poses or {}},
               stereo=stereo, intrinsics=known, distortion=distortion)


def camera_pose():
    """Above and behind the base, looking forward and 45 degrees down."""
    forward = np.array([np.cos(np.radians(45)), 0.0, -np.sin(np.radians(45))])
    right = np.array([0.0, -1.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    T[:3, 3] = [-0.15, -0.12, 0.45]
    return T


def test_pinhole_pair_matches_the_rendered_cameras():
    stereo = Stereo.from_pinhole(W, H, FOV, BASELINE, matcher="sgbm")
    assert stereo.baseline == pytest.approx(BASELINE)
    assert stereo.fx == pytest.approx((H / 2) / np.tan(np.radians(FOV) / 2))
    depth = 0.7
    stereo.matcher = lambda left, right: np.full((H, W), stereo.fx * BASELINE / depth, np.float32)
    z, points = stereo.compute(np.zeros((H, W, 3), np.uint8), np.zeros((H, W, 3), np.uint8))
    assert np.nanmax(np.abs(z - depth)) < 1e-4
    centre = points[H // 2, W // 2]
    assert abs(centre[0]) < 2e-3 and abs(centre[1]) < 2e-3


def test_points_are_in_the_camera_frame_and_the_base_frame_once_calibrated():
    cam = np.array([[[0.1, -0.05, 0.7], [0.0, 0.02, 0.65]]], np.float32)
    stereo = {"zed_left": ("zed_right", FakeStereo(cam))}
    arm = make_arm({"zed_left": intrinsics()}, stereo=stereo)
    assert arm.depth_cameras() == ["zed_left"] and arm.calibrated_cameras() == []
    assert np.allclose(arm.points("zed_left"), cam)
    with pytest.raises(ValueError, match="not calibrated"):
        arm.points("zed_left", frame="base")
    T = camera_pose()
    arm = make_arm({"zed_left": intrinsics()}, stereo=stereo, poses={"zed_left": {"pose": T.tolist(), "calibrated": "x"}})
    assert arm.calibrated_cameras() == ["zed_left"]
    assert np.allclose(arm.camera_pose("zed_left"), T)
    assert np.allclose(arm.points("zed_left", frame="base"), cam @ T[:3, :3].T + T[:3, 3], atol=1e-6)
    with pytest.raises(ValueError, match="frame"):
        arm.points("zed_left", frame="world")


def test_project_and_pixel_to_plane_invert_each_other_through_lens_distortion():
    D = np.array([-0.17, 0.03, 0.0005, -0.0003, 0.0])
    arm = make_arm({"zed_left": intrinsics()}, poses={"zed_left": camera_pose()}, distortion={"zed_left": D})
    for xyz in ([0.3, 0.05, 0.0], [0.4, -0.1, 0.08]):
        u, v = arm.project("zed_left", xyz)
        assert np.allclose(arm.pixel_to_plane("zed_left", u, v, z=xyz[2]), xyz, atol=2e-3)
    assert len(arm.project("zed_left", [[0.3, 0, 0], [0.35, 0, 0]])) == 2
    with pytest.raises(ValueError, match="behind the camera"):
        arm.project("zed_left", [-1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="not calibrated"):
        arm.project("wrist_cam", [0.3, 0, 0])


def test_a_bad_camera_pose_is_refused_at_startup():
    with pytest.raises(ValueError, match="rigid transform"):
        make_arm({"zed_left": intrinsics()}, poses={"zed_left": np.ones((4, 4))})
    with pytest.raises(ValueError, match="intrinsics are unknown"):
        make_arm({}, poses={"zed_left": camera_pose()})
    assert make_arm({}, poses={"top": np.ones((4, 4))}).calibrated_cameras() == [], "cameras the model lacks are ignored"


def test_intrinsics_are_known_per_camera():
    arm = make_arm({"zed_left": intrinsics()})
    assert np.allclose(arm.camera_matrix("zed_left"), intrinsics(), atol=1e-4)
    with pytest.raises(ValueError, match="unknown"):
        arm.camera_matrix("wrist_cam")


def test_the_harness_passes_intrinsics_from_stereo_and_sim():
    robot = SimpleNamespace(camera_calibration=lambda: {
        "wrist_cam": {"K": np.eye(3), "pose": np.eye(4), "link": "end_link"},
        "zed_left": {"K": np.eye(3) * 2, "pose": np.eye(4), "link": None},
        "top": {"K": np.eye(3), "pose": np.eye(4), "link": None}})
    harness = SimpleNamespace(robot=robot, cameras=["zed_left", "wrist_cam"])
    stereo = SimpleNamespace(K=np.eye(3) * 3)
    out = Harness._intrinsics(harness, {"zed_left": ("zed_right", stereo)})
    assert set(out) == {"zed_left", "wrist_cam"}
    assert np.allclose(out["zed_left"], np.eye(3) * 3) and np.allclose(out["wrist_cam"], np.eye(3))


def test_the_prompt_gives_no_task_scene_or_camera_placement():
    for word in ("table", "cube", "task notes", "zed", "wrist_cam", "seen from"):
        assert word not in SYSTEM_PROMPT


def test_velocity_and_torque_come_from_the_motors():
    arm = make_arm({})
    with pytest.raises(ValueError, match="does not report joint velocity"):
        arm.velocity()
    arm.controller.obs |= {"a.vel": 1.23456, "a.torq": -0.5}
    assert arm.velocity() == {"a": 1.235}
    assert arm.torque() == {"a": -0.5}


def test_limits_list_the_joints_the_workspace_and_the_speed():
    arm = make_arm({})
    assert arm.limits() == {"joints": {"a": [-180.0, 180.0]}, "workspace": {}, "speed_deg_s": 45.0,
                            "tol": [arm.ik_tol_m, arm.ik_tol_deg]}


def test_show_takes_any_image_array():
    arm = make_arm({})
    depth = np.array([[0.5, 1.0], [np.nan, 1.5]], np.float32)
    assert arm.show(depth, label="depth") == "shown depth"
    assert arm.show(np.zeros((4, 6, 3), np.uint8), crop=[0, 0, 3, 2]) == "shown image, crop [0, 0, 3, 2] of 6x4"
    assert arm.show("zed_left") == "shown zed_left"
    shown, _ = arm.end_call()
    grey = shown[0]["image"]
    assert grey.shape == (2, 2, 3) and grey.dtype == np.uint8
    assert grey[0, 0, 0] == 0 and grey[1, 1, 0] == 255 and grey[1, 0, 0] == 0 and grey[0, 1, 0] == 128
    assert shown[1]["image"].shape == (2, 3, 3)
    assert [s["label"] for s in shown] == ["depth", "image, crop [0, 0, 3, 2] of 6x4", "zed_left"]
    assert np.array_equal(to_rgb(np.ones((2, 2), bool)), np.full((2, 2, 3), 255, np.uint8))
    assert to_rgb(np.zeros((2, 2, 4), np.uint8)).shape == (2, 2, 3)
    for bad in ("not a camera", np.zeros((2, 2, 2)), np.zeros(5), np.array([["a"]]), None):
        with pytest.raises(ValueError):
            arm.show(bad)


def test_every_image_the_model_gets_is_labelled_with_its_size():
    fake = SimpleNamespace(opts={"jpeg_quality": 90}, record_root=None)
    fake._jpeg = lambda image: Harness._jpeg(fake, image)
    upload = Harness._jpeg(fake, np.zeros((20, 30, 3), np.uint8))
    sent, refs = Harness._encode(fake, [{"label": "zed_left", "image": np.zeros((H, W, 3), np.uint8)},
                                        {"label": "goal 1: stacked", "jpeg": upload}])
    assert [s["label"] for s in sent] == ["zed_left (672x376)", "goal 1: stacked (30x20)"]
    assert [r["label"] for r in refs] == [s["label"] for s in sent]


def test_the_status_line_spells_out_the_gripper_and_the_fingers():
    state = {"gripper": 0.008, "end_effector": {"xyz": [0.26, 0.0, 0.2], "rpy": [0.0, 90.0, 0.0],
                                                 "approach": [0.0, 0.0, -1.0], "closing": [0.0, 1.0, 0.0]}}
    line = Harness._status_line(SimpleNamespace(arm=SimpleNamespace(state=lambda: state)))
    assert line.startswith("gripper 0.01 (0 closed, 1 open)")
    assert line.endswith("deg, approach [0.0, 0.0, -1.0], closing [0.0, 1.0, 0.0]")


def test_a_shown_crop_or_scaled_image_says_what_it_came_from():
    arm = make_arm({})
    arm.show("zed_left", crop=[10, 20, 110, 70])
    arm.show(np.zeros((800, 1600), np.uint8), label="mask")
    arm.show("wrist_cam", label="wrist")
    labels = [s["label"] for s in arm.shown]
    assert labels == ["zed_left, crop [10, 20, 110, 70] of 672x376", "mask, scaled from 1600x800", "wrist"]


def _calling_harness(finished=None, call_views="moved", moved=True):
    import threading

    image = np.zeros((H, W, 3), np.uint8)
    fake = SimpleNamespace(
        lock=threading.Lock(), active=True, calls=0, last_return=None, record_root=None,
        cameras=["zed_left", "wrist_cam"],
        opts={"jpeg_quality": 90, "show_max_side": 672, "max_output_chars": 4000, "exec_timeout_s": 60,
              "call_views": call_views},
        controller=SimpleNamespace(enqueue_events=lambda rows: None, stop=lambda: None,
                                   latest_observation=lambda: ({"zed_left": image, "wrist_cam": image[:, :640]}, 0)),
        sandbox=SimpleNamespace(run=lambda code: SimpleNamespace(output="ok", error="", timed_out=False)),
        arm=SimpleNamespace(begin_call=lambda: None, moved=moved,
                            end_call=lambda: ([{"label": "mask", "image": np.zeros((4, 6), np.uint8)}], finished)),
        _surface_control_error=lambda: None, _live=lambda entry: None, _status_line=lambda: "status",
        _end=lambda success, summary: {})
    for name in ("_frame", "_views", "_jpeg", "_encode"):
        setattr(fake, name, getattr(Harness, name).__get__(fake))
    return fake


def test_every_call_returns_each_cameras_view_after_what_it_showed():
    out = Harness.execute_code(_calling_harness(), "print('ok')")
    assert [i["label"] for i in out["images"]] == [
        "mask (6x4)", "zed_left after the call (672x376)", "wrist_cam after the call (640x376)"]
    assert "after the call" in SYSTEM_PROMPT


def test_a_call_that_ends_the_episode_or_has_views_off_returns_only_what_it_showed():
    for fake in (_calling_harness(finished=(True, "")), _calling_harness(call_views=False),
                 _calling_harness(moved=False)):
        out = Harness.execute_code(fake, "done(True)")
        assert [i["label"] for i in out["images"]] == ["mask (6x4)"]


def test_call_views_true_returns_the_views_even_when_nothing_moved():
    out = Harness.execute_code(_calling_harness(call_views=True, moved=False), "print('ok')")
    assert [i["label"] for i in out["images"]][1:] == ["zed_left after the call (672x376)",
                                                       "wrist_cam after the call (640x376)"]


def test_a_calls_intent_is_recorded_before_its_code_and_a_missing_one_is_asked_for():
    rows, live = [], []
    fake = _calling_harness()
    fake.controller.enqueue_events = rows.extend
    fake._live = live.append
    out = Harness.execute_code(fake, "print('ok')", None, "The cup is upright. I'll look first.")
    args = json.loads(rows[0]["tool_calls"][0]["function"]["arguments"])
    assert list(args) == ["intent", "code"] and args["intent"] == "The cup is upright. I'll look first."
    assert live[0]["intent"] == "The cup is upright. I'll look first."
    assert "intent" not in out["output"]
    assert "takes an \"intent\"" in Harness.execute_code(_calling_harness(), "print('ok')", None, "  ")["output"]
    assert "intent" not in Harness.execute_code(_calling_harness(), "print('ok')")["output"]
    assert EXECUTE_CODE_SCHEMA["function"]["parameters"]["required"] == ["intent", "code"]
