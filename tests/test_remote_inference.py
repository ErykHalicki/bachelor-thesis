"""Remote inference (eval `server:`) end to end over a loopback socket, with only
checkpoint loading stubbed: a remote rollout must drive the robot exactly as a local one,
and nothing the robot box lacks (model, norm stats, column layout) is needed there."""

import socket
import threading
import time

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from thesis.experiments.eval import build_eval
from thesis.experiments.eval import chunking
from thesis.experiments.eval.chunking import RemoteDriver
from thesis.experiments.eval import serving
from thesis.utils import wire
from thesis.utils.smoothing import smooth_actions
from thesis.utils.wire import Envelope, MessageType, listen, recv, rgb, send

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
        self.core = wire.Server({"policy": serving.PolicySession}, {"device": "cpu"})
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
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
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            self.core.serve_client(conn)
        finally:
            conn.close()

    def close(self):
        self._sock.close()
        self._thread.join(timeout=2)


@pytest.fixture
def server(monkeypatch):
    inst = Server(RecordingPolicy())
    monkeypatch.setattr(serving, "load_model", inst.load_model)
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
    """A camera frame crosses as JPEG and comes back RGB, not BGR."""
    frame = np.zeros((16, 24, 3), dtype=np.uint8)
    frame[:, :, 0] = 200
    sent = Envelope(MessageType.DESCRIBE, request_id=wire.new_id(), body={"img": rgb(frame, 100)})
    out = wire.decode(wire.encode(sent)).body["img"]
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert out[..., 0].mean() > 150 and out[..., 2].mean() < 50


def test_the_wire_never_unpickles():
    """A pickle payload is refused as malformed, never executed."""
    import pickle

    with pytest.raises(wire.ProtocolError):
        wire.decode(pickle.dumps({"type": "predict"}))


def test_only_the_conditioned_offsets_cross_the_wire(server, monkeypatch):
    """One frame per offset crosses, not one per buffered tick."""
    server.model.obs_len = 8
    server.model.conditioning = {"pixels": {"from": "observation.images.cam"}}
    server.model.field_offsets = {"observation.images.cam": [-7, 0]}

    encoded = []
    original = chunking.rgb

    def counting_rgb(frame, quality):
        encoded.append(frame.shape)
        return original(frame, quality)

    monkeypatch.setattr(chunking, "rgb", counting_rgb)
    run_eval(remote_cfg(server, episodes=1), FakeRobot(), None, monkeypatch, ["", "y"])

    assert len(encoded) == 4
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


def test_a_second_client_is_refused_while_a_session_is_open(server):
    from thesis.envs.robots import observation_features

    cfg = remote_cfg(server)
    features = observation_features(FakeRobot())
    first = RemoteDriver(cfg, features, cfg.run)
    try:
        with pytest.raises(RuntimeError, match="another client"):
            RemoteDriver(cfg, features, cfg.run)
        assert wire.status(server.address)["busy"]
    finally:
        first.close()
    RemoteDriver(cfg, features, cfg.run).close()


def test_status_reports_whether_a_session_is_open(server):
    from thesis.envs.robots import observation_features

    cfg = remote_cfg(server)
    assert not wire.status(server.address)["busy"]
    driver = RemoteDriver(cfg, observation_features(FakeRobot()), cfg.run)
    assert wire.status(server.address)["sessions"] == {"policy": cfg.run}
    driver.close()


def test_async_remote_rollout_drives_every_step(server, monkeypatch):
    robot = FakeRobot()
    cfg = remote_cfg(server, episodes=1, inference={"mode": "async", "refill_s": 1.0})
    run_eval(cfg, robot, None, monkeypatch, ["", "y"])
    assert len(robot.sent) == cfg.max_episode_steps
    assert len(server.model.values) >= 2


OBS_FEATURES = {"observation.state": {"dtype": "float32", "shape": (3,),
                                      "names": ["a", "b", "c"]}}
ACK = {"step": 7, "columns": ["observation.state"], "offsets": [-1, 0],
       "execute_len": 2, "action_offsets": [-3, -2, -1]}


def _canned_session(ack, chunks):
    """Stand-in for scripts/serve.py: record what arrives, reply with canned chunks."""
    sock = listen("127.0.0.1", 0)
    requests = []

    def handle():
        conn, _ = sock.accept()
        with conn:
            pending = list(chunks)
            while True:
                try:
                    request = recv(conn)
                except ConnectionError:
                    return
                requests.append(request)
                if request.message_type is MessageType.OPEN:
                    body = {**ack, "instance_id": "inst", "session_id": "sess"}
                    send(conn, Envelope(MessageType.ACCEPTED, "inst", "sess",
                                        request.generation, request.request_id, body))
                elif request.message_type is MessageType.OBSERVATION:
                    send(conn, request.reply(MessageType.ACTION, {"actions": pending.pop(0)}))
                else:
                    send(conn, request.reply(MessageType.ACK, {}))
                    return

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


def _observations(requests):
    return [r.body for r in requests if r.message_type is MessageType.OBSERVATION]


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

    predicts = _observations(requests)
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
    assert _observations(requests)[0]["actions"] == []


def test_each_episode_is_a_new_generation():
    chunks = [np.zeros((2, 2)), np.zeros((2, 2))]
    driver, thread, requests = _canned_session(ACK, chunks)
    driver.step({"observation.state": np.zeros(3, np.float32)})
    driver.reset()
    driver.step({"observation.state": np.zeros(3, np.float32)})
    driver.close()
    thread.join(timeout=5)
    gens = [r.generation for r in requests if r.message_type is MessageType.OBSERVATION]
    assert gens[1] == gens[0] + 1


class Planned(chunking.BaseDriver):
    """Chunk `c` (planned at tick c) is [c*100, c*100+1, ...]; calls after the first
    block until the test releases them."""

    def __init__(self, inference, execute_len=10):
        self.calls, self.release = [], threading.Event()
        self._configure(["s"], [0], execute_len,
                        cfg={"fps": 10, "inference": inference})

    def predict_window(self, window, actions=()):
        cursor = self.steps_taken
        self.calls.append(cursor)
        if len(self.calls) > 1:
            assert self.release.wait(5)
        return [np.array([cursor * 100 + k], np.float32) for k in range(self.execute_len)]

    def wait(self, done):
        deadline = time.time() + 5
        while not done():
            assert time.time() < deadline
            time.sleep(0.001)


def _run(driver, ticks, release_at=None):
    out = []
    for t in range(ticks):
        if t == release_at:
            driver.release.set()
            driver.wait(lambda: driver._async._future[0].done())
        out.append(float(driver.step({"s": 0.0})[0]))
    return out


def test_async_requests_at_the_refill_threshold_and_trims_the_past():
    driver = Planned({"mode": "async", "refill_s": 0.35})
    # 3 ticks of playback left (0.3 s <= 0.35 s) at tick 7; the reply lands at tick 9
    assert _run(driver, 11, release_at=9) == [*range(9), 702, 703]
    assert driver.calls == [0, 7]
    assert driver._async.stats["trimmed"] == 2
    driver.close()


def test_async_blends_the_first_overlapping_slots():
    driver = Planned({"mode": "async", "refill_s": 0.35, "blend_steps": 1, "blend_weight": 0.5})
    assert _run(driver, 11, release_at=9) == [*range(9), (9 + 702) / 2, 703]
    driver.close()


def test_async_append_queues_the_whole_chunk_behind_the_current_one():
    driver = Planned({"mode": "async", "merge": "append", "refill_s": 0.35})
    assert _run(driver, 11, release_at=9) == [*range(10), 700]
    driver.close()


def test_async_blocks_when_the_buffer_runs_dry():
    driver = Planned({"mode": "async", "refill_s": 0.35}, execute_len=4)
    threading.Timer(0.05, driver.release.set).start()
    # requested at tick 1, starved at tick 4: the 3 ticks between are trimmed
    assert _run(driver, 5) == [0, 1, 2, 3, 103]
    assert driver._async.stats["starved"] == 1
    assert "starve" in driver.take_latency()
    driver.close()


def test_a_reply_from_the_previous_episode_is_dropped():
    driver = Planned({"mode": "async", "refill_s": 0.35})
    _run(driver, 8)
    driver.wait(lambda: driver.calls == [0, 7])
    driver.reset()
    driver.release.set()
    assert float(driver.step({"s": 0.0})[0]) == 0.0
    assert driver.calls == [0, 7, 0]
    driver.close()


def test_sync_is_the_default_and_never_prefetches():
    driver = Planned({})
    driver.release.set()
    assert _run(driver, 11) == [*range(10), 1000]
    assert driver._async is None


def test_unknown_inference_keys_are_refused():
    with pytest.raises(ValueError, match="refil_s"):
        chunking.inference_settings({"inference": {"refil_s": 1}})
