"""SAM3 segmentation for the agent harness without the model: the served segmenter's wire
round trip (JPEG in, bit-packed masks out), and arm.segment/arm.locate on a fake segmenter
and a synthetic point cloud."""

import socket
import threading

import numpy as np
import pytest

from thesis.experiments.agent.api import SYSTEM_PROMPT
from thesis.experiments.agent.arm import Arm
from thesis.utils import segment, wire

H, W = 37, 53


class FakeSegmenter:
    """Returns `instances` (worst first, to check the order) and remembers what it was asked."""

    model_id = "fake/sam3"

    def __init__(self, instances=None, **kw):
        self.kw, self.calls = kw, []
        self.instances = instances if instances is not None else _instances(H, W)

    def __call__(self, image, text, threshold=None):
        self.calls.append((np.asarray(image), text, threshold))
        keep = [i for i in self.instances if threshold is None or i["score"] >= threshold]
        return sorted(keep, key=lambda i: -i["score"])

    def warmup(self, size=(672, 376)):
        return "fake"


def _instances(h, w):
    a, b = np.zeros((h, w), bool), np.zeros((h, w), bool)
    a[3:9, 4:20] = True
    b[20:30, 30:51] = True
    return [{"score": 0.5, "box": [30.0, 20.0, 51.0, 30.0], "mask": b},
            {"score": 0.9, "box": [4.0, 3.0, 20.0, 9.0], "mask": a}]


def test_packed_masks_round_trip_at_any_size():
    inst = _instances(H, W)
    reply = segment.pack(inst, (H, W))
    assert reply["masks"].shape == (2, H, -(-W // 8))
    back = segment.unpack(reply)
    for x, y in zip(inst, back):
        np.testing.assert_array_equal(x["mask"], y["mask"])
        assert y["score"] == pytest.approx(x["score"]) and y["box"] == x["box"]
    assert segment.unpack(segment.pack([], (H, W))) == []


def test_a_served_segmenter_gives_what_the_local_one_does(monkeypatch):
    built = []

    def factory(**kw):
        built.append(FakeSegmenter(**kw))
        return built[-1]

    monkeypatch.setattr(segment, "Segmenter", factory)
    stop, ready = threading.Event(), threading.Event()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    threading.Thread(target=wire.serve, args=(wire.Server({"segment": segment.SegmenterSession}), "127.0.0.1", port),
                     kwargs={"ready": ready, "stop": stop}, daemon=True).start()
    assert ready.wait(5)
    try:
        remote = segment.make_segmenter({"server": f"127.0.0.1:{port}", "threshold": 0.3, "warmup": False})
        assert isinstance(remote, segment.RemoteSegmenter)
        assert remote.warmup((W, H)) == f"fake on 127.0.0.1:{port}"
        assert built[-1].kw == {"threshold": 0.3}
        image = np.full((H, W, 3), 120, np.uint8)
        found = remote(image, "red cup")
        sent, text, threshold = built[-1].calls[-1]
        assert text == "red cup" and threshold is None and sent.shape == (H, W, 3)
        assert np.abs(sent.astype(int) - 120).max() <= 3
        assert [i["score"] for i in found] == pytest.approx([0.9, 0.5])
        np.testing.assert_array_equal(found[0]["mask"], _instances(H, W)[1]["mask"])
        assert [i["score"] for i in remote(image, "red cup", 0.6)] == pytest.approx([0.9])
        assert remote(image, "red cup", 0.99) == []
        built[-1].instances = _instances(376, 672)
        full = remote(np.zeros((376, 672, 3), np.uint8), "cup")
        np.testing.assert_array_equal(full[0]["mask"], _instances(376, 672)[1]["mask"])
        remote.session._drop()
        assert len(remote(image, "cup")) == 2
        remote.close()
    finally:
        stop.set()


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


IH, IW = 120, 160


def _pose():
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T[:3, 3] = [0.0, 0.0, 0.5]
    return T


def _scene():
    """Camera-frame points: a table 0.5 m ahead and a box in front of it at rows 40..70,
    columns 60..100, 0.4..0.44 m ahead; the mask overhangs the box by 2 px onto the table."""
    v, u = np.mgrid[0:IH, 0:IW].astype(np.float32)
    points = np.stack([(u - IW / 2) * 0.002, (v - IH / 2) * 0.002, np.full_like(u, 0.5)], axis=-1)
    box = (v >= 40) & (v < 70) & (u >= 60) & (u < 100)
    points[box, 2] = 0.4 + (u[box] - 60) / 40 * 0.04
    mask = (v >= 38) & (v < 72) & (u >= 58) & (u < 102)
    return points, box, mask


def _arm(segmenter, calibrated=True, depth=True):
    points, _, _ = _scene()
    obs = {"a.pos": 0.0, "zed_left": np.full((IH, IW, 3), 1, np.uint8), "zed_right": np.zeros((IH, IW, 3), np.uint8),
           "wrist_cam": np.full((IH, IW, 3), 2, np.uint8)}
    K = np.array([[100.0, 0, IW / 2], [0, 100.0, IH / 2], [0, 0, 1]])
    poses = {"zed_left": {"pose": _pose().tolist()}} if calibrated else {}
    stereo = {"zed_left": ("zed_right", FakeStereo(points))} if depth else {}
    return Arm(FakeController(obs), FakeChain(), {}, ["zed_left", "wrist_cam"], {"camera_poses": poses},
               stereo=stereo, intrinsics={"zed_left": K}, segmenter=segmenter)


def test_locate_gives_the_object_not_the_table_behind_its_edge():
    points, box, mask = _scene()
    fake = FakeSegmenter([{"score": 0.8, "box": [58.0, 38.0, 102.0, 72.0], "mask": mask}])
    found = _arm(fake).locate("box")
    assert len(found) == 1
    hit = found[0]
    T = _pose()
    base = points[box] @ T[:3, :3].T + T[:3, 3]
    np.testing.assert_allclose(hit["xyz"], np.median(base, axis=0), atol=0.004)
    assert hit["top_z"] == pytest.approx(np.percentile(base[:, 2], 95), abs=0.004)
    size = np.percentile(base, 95, axis=0) - np.percentile(base, 5, axis=0)
    np.testing.assert_allclose(hit["size"], size, atol=0.006)
    assert hit["size"][0] < 0.05
    assert hit["center_px"] == pytest.approx([79.5, 54.5]) and hit["pixels"] == int(mask.sum())
    assert isinstance(hit["xyz"], list) and isinstance(hit["score"], float)


def test_the_default_camera_is_the_first_calibrated_depth_camera():
    fake = FakeSegmenter(_instances(IH, IW))
    arm = _arm(fake)
    arm.locate("cup")
    assert fake.calls[-1][0][0, 0, 0] == 1
    found = arm.locate("cup", "wrist_cam")
    assert fake.calls[-1][0][0, 0, 0] == 2
    assert [f["score"] for f in found] == [0.9, 0.5] and found[0]["xyz"] is None and found[0]["size"] is None
    masks = arm.segment("cup", "wrist_cam")
    assert masks[0]["mask"].dtype == bool and masks[0]["mask"].shape == (IH, IW)
    uncalibrated = FakeSegmenter(_instances(IH, IW))
    hits = _arm(uncalibrated, calibrated=False).locate("cup")
    assert uncalibrated.calls[-1][0][0, 0, 0] == 1 and hits[0]["xyz"] is None
    no_depth = FakeSegmenter(_instances(IH, IW))
    _arm(no_depth, depth=False).locate("cup")
    assert no_depth.calls[-1][0][0, 0, 0] == 1


def test_segment_and_locate_refuse_clearly():
    with pytest.raises(ValueError, match="agent.segment"):
        _arm(None).locate("cup")
    arm = _arm(FakeSegmenter(_instances(IH, IW)))
    with pytest.raises(ValueError, match="no camera"):
        arm.segment("cup", "side_cam")
    with pytest.raises(ValueError, match="text must name"):
        arm.locate("  ")
    assert arm.locate("cup", "zed_left") and _arm(FakeSegmenter([])).locate("cup") == []
    assert {"arm.segment", "arm.locate"} <= set(arm.handlers())
    assert "arm.locate(text" in SYSTEM_PROMPT and "arm.segment(text" in SYSTEM_PROMPT
