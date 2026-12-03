"""Remote inference (eval `server:`) end to end over a loopback socket, with only
checkpoint loading stubbed: a remote rollout must drive the robot exactly as a local one,
and nothing the robot box lacks (model, norm stats, column layout) is needed there."""

import socket
import threading

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from thesis.experiments.eval import build_eval
from thesis.experiments.eval.chunking import RemoteDriver
from thesis.scripts import serve
from thesis.utils.smoothing import smooth_actions
from thesis.utils.wire import decode_jpeg, encode_jpeg, listen, recv_msg, send_msg

from test_lerobot_eval import FakePolicy, FakeRobot, _cfg


class RecordingPolicy(FakePolicy):
    def __init__(self):
        super().__init__()
        self.values = []

    def predict(self, obs):
        self.values.append({k: v.clone() for k, v in obs.items()})
        return super().predict(obs)


class Server:
    def __init__(self, model):
        self.model = model
        self.step = 4200
        self.runs = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        self.address = "127.0.0.1:%d" % self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def load_model(self, run_path, device, cache, overrides=()):
        self.runs.append(run_path)
        self.overrides = list(overrides)
        return self.model, self.step

    def _accept_loop(self):
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            try:
                serve.serve_client(conn, "cpu", {})
            finally:
                conn.close()

    def close(self):
        self._sock.close()
        self._thread.join(timeout=2)


@pytest.fixture
def server(monkeypatch):
    inst = Server(RecordingPolicy())
    monkeypatch.setattr(serve, "load_model", inst.load_model)
    yield inst
    inst.close()


def remote_cfg(server, **over):
    return _cfg(server=server.address, run="me/proj/abcd1234", **over)


def run_eval(cfg, robot, model, monkeypatch, tags):
    ev = build_eval(cfg)
    monkeypatch.setattr(ev, "_make_robot", lambda: robot)
    answers = iter(tags)
    monkeypatch.setattr("thesis.experiments.eval.lerobot.prompt", lambda *a: next(answers))
    return ev, ev.run(model)


def test_remote_rollout_matches_local(server, monkeypatch):
    local_robot = FakeRobot()
    _, local = run_eval(_cfg(), local_robot, FakePolicy(), monkeypatch, ["", "y", "", ""])

    remote_robot = FakeRobot()
    _, result = run_eval(remote_cfg(server), remote_robot, None, monkeypatch, ["", "y", "", ""])

    assert remote_robot.sent == local_robot.sent
    assert result.metrics == local.metrics
    assert result.videos.keys() == local.videos.keys()
    assert server.runs == ["me/proj/abcd1234"]


def test_images_survive_the_wire_as_uint8_tensors(server, monkeypatch):
    ev, _ = run_eval(remote_cfg(server, episodes=1), FakeRobot(), None, monkeypatch, ["", "y"])
    assert ev.checkpoint_step == 4200
    assert server.model.seen[0]["observation.images.cam"] == (1, 2, 3, 32, 32)
    assert server.model.seen[0]["observation.state"] == (1, 2, 2)


def test_jpeg_round_trip_preserves_rgb_channel_order():
    """The encoder converts RGB->BGR for cv2 and the decoder has to undo it."""
    rgb = np.zeros((16, 24, 3), dtype=np.uint8)
    rgb[:, :, 0] = 200
    out = decode_jpeg(encode_jpeg(rgb, quality=100))
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert out[..., 0].mean() > 150 and out[..., 2].mean() < 50


def test_only_the_conditioned_offsets_cross_the_wire(server, monkeypatch):
    """One frame per offset crosses, not one per buffered tick."""
    server.model.obs_len = 8
    server.model.conditioning = {"pixels": {"from": "observation.images.cam"}}
    server.model.field_offsets = {"observation.images.cam": [-7, 0]}

    decoded = []
    original = serve.decode_jpeg

    def counting_decode(data):
        decoded.append(len(data))
        return original(data)

    monkeypatch.setattr(serve, "decode_jpeg", counting_decode)
    run_eval(remote_cfg(server, episodes=1), FakeRobot(), None, monkeypatch, ["", "y"])

    assert len(decoded) == 4
    assert server.model.seen[0]["observation.images.cam"] == (1, 2, 3, 32, 32)


def test_slices_are_applied_server_side(server, monkeypatch):
    cfg = remote_cfg(server)
    cfg.columns = {"joints": "observation.state"}
    cfg.slices = {"joints": ["j2"]}
    server.model.conditioning = {"state": {"from": "joints"}}
    run_eval(cfg, FakeRobot(), None, monkeypatch, ["", "", "", ""])
    assert server.model.seen[0]["joints"] == (1, 2, 1)


def test_execute_len_override_crosses_the_wire(server, monkeypatch):
    robot = FakeRobot()
    cfg = remote_cfg(server, episodes=1, max_episode_steps=FakePolicy.chunk_len)
    cfg.execute_len = FakePolicy.chunk_len
    run_eval(cfg, robot, None, monkeypatch, ["", "y"])

    assert len(robot.sent) == FakePolicy.chunk_len
    assert len(server.model.values) == 1


def test_sampling_overrides_cross_the_wire(server, monkeypatch):
    """The server caches one model across sessions, so a knob the next client leaves
    unset must fall back to the trained value, not inherit the previous client's."""
    server.model.num_flow_steps, server.model.cfg_scale = 10, 1.0
    cfg = remote_cfg(server, episodes=1, num_flow_steps=2, cfg_scale=1.5)
    ev, _ = run_eval(cfg, FakeRobot(), None, monkeypatch, ["", "y"])
    assert server.model.num_flow_steps == 2
    assert server.model.cfg_scale == 1.5
    assert ev.sampling == {"num_flow_steps": 2, "cfg_scale": 1.5}

    run_eval(remote_cfg(server, episodes=1), FakeRobot(), None, monkeypatch, ["", "y"])
    assert server.model.num_flow_steps == 10


def test_action_filter_is_applied_server_side(server, monkeypatch):
    zigzag = torch.tensor([[0.0, 0.0], [3.0, -3.0], [0.0, 0.0], [3.0, -3.0]]).unsqueeze(0)
    server.model.predict = lambda obs: {"action": zigzag.clone()}

    raw, filtered = FakeRobot(), FakeRobot()
    run_eval(remote_cfg(server, episodes=1), raw, None, monkeypatch, ["", "y"])
    cfg = remote_cfg(server, episodes=1)
    cfg.action_filter = {"enabled": True, "window": 5, "poly_order": 2}
    run_eval(cfg, filtered, None, monkeypatch, ["", "y"])

    assert raw.sent != filtered.sent
    expected = smooth_actions(zigzag, window=5, poly_order=2)[0, : FakePolicy.execute_len]
    for sent, want in zip(filtered.sent, expected, strict=False):
        assert sent["j1"] == pytest.approx(float(want[0]), abs=1e-5)
        assert sent["j2"] == pytest.approx(float(want[1]), abs=1e-5)


def test_normalization_happens_on_the_server(server, monkeypatch):
    server.model.norm_stats = {
        "observation.state": {"mean": [1.0, 1.0], "std": [2.0, 2.0]},
        "action": {"mean": [10.0, 10.0], "std": [2.0, 2.0]},
    }
    server.model.norm_method = "mean_std"
    robot = FakeRobot()
    run_eval(remote_cfg(server, episodes=1), robot, None, monkeypatch, ["", "y"])

    seen = server.model.values[0]["observation.state"]
    assert torch.allclose(seen[0, -1], torch.tensor([0.0, 0.5]))
    assert robot.sent[0] == {"j1": 10.0, "j2": 12.0}


def test_server_survives_a_failed_client_and_serves_the_next(server, monkeypatch):
    broken = dict(server.model.conditioning)
    server.model.conditioning = {"state": {"from": "observation.ghost"}}
    with pytest.raises(RuntimeError, match="observation.ghost"):
        run_eval(remote_cfg(server), FakeRobot(), None, monkeypatch, [""])

    server.model.conditioning = broken
    _, result = run_eval(remote_cfg(server, episodes=1), FakeRobot(), None, monkeypatch, ["", "y"])
    assert result.metrics["success_rate"] == 100.0


def test_missing_run_is_a_clear_error(server, monkeypatch):
    with pytest.raises(ValueError, match="load="):
        run_eval(_cfg(server=server.address, run=None), FakeRobot(), None, monkeypatch, [""])


def test_model_overrides_cross_the_wire(server, monkeypatch):
    cfg = remote_cfg(server, episodes=1, model_overrides=["algorithm.inference_streams=[action]"])
    run_eval(cfg, FakeRobot(), None, monkeypatch, ["", "y"])
    assert server.overrides == ["algorithm.inference_streams=[action]"]


OBS_FEATURES = {"observation.state": {"dtype": "float32", "shape": (3,),
                                      "names": ["a", "b", "c"]}}
ACK = {"ok": True, "step": 7, "columns": ["observation.state"], "offsets": [-1, 0],
       "execute_len": 2, "action_offsets": [-3, -2, -1]}


def _canned_session(ack, chunks):
    """Stand-in for scripts/serve.py: record what arrives, reply with canned chunks."""
    sock = listen("127.0.0.1", 0)
    requests = []

    def handle():
        conn, _ = sock.accept()
        with conn:
            for reply in [ack] + [{"actions": c} for c in chunks]:
                requests.append(recv_msg(conn))
                send_msg(conn, reply)

    thread = threading.Thread(target=handle, daemon=True)
    thread.start()
    driver = RemoteDriver(
        OmegaConf.create({"server": f"127.0.0.1:{sock.getsockname()[1]}",
                          "server_timeout": 10, "image_size": None, "columns": {},
                          "slices": {}, "action_filter": {}, "execute_len": None}),
        OBS_FEATURES,
        run="e/p/abc",
    )
    return driver, thread, requests


def test_the_client_sends_the_action_history_it_actually_executed():
    chunks = [np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([[3.0, 3.0], [4.0, 4.0]])]
    driver, thread, requests = _canned_session(ACK, chunks)
    assert driver.action_offsets == [-3, -2, -1]
    assert driver.action_len == 3
    assert driver.checkpoint_step == 7

    emitted = [driver.step({"observation.state": np.full(3, t, np.float32)})
               for t in range(4)]
    driver.close()
    thread.join(timeout=5)

    predicts = [r for r in requests if r.get("type") == "predict"]
    assert len(predicts) == 2
    assert predicts[0]["actions"] == [None, None, None]
    sent = predicts[1]["actions"]
    assert sent[0] is None
    assert [list(a) for a in sent[1:]] == [list(emitted[0]), list(emitted[1])]


def test_a_server_that_declares_no_action_offsets_buffers_nothing():
    ack = {k: v for k, v in ACK.items() if k != "action_offsets"}
    driver, thread, requests = _canned_session(ack, [np.array([[1.0, 1.0], [2.0, 2.0]])])
    assert driver.action_offsets == [] and driver.action_len == 0
    driver.step({"observation.state": np.zeros(3, np.float32)})
    driver.close()
    thread.join(timeout=5)
    assert [r for r in requests if r.get("type") == "predict"][0]["actions"] == []
