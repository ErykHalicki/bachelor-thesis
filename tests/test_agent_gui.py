"""The evaluation GUI against a fake harness served over the real wire (the server's own
session kinds) and a fake model: connecting, goals, an episode through its verdict, an
abort, and the page's HTTP API. No robot, no GPU, no browser."""

import json
import socket
import threading
import time
import urllib.request

import numpy as np
import pytest

from thesis.experiments.agent import gui
from thesis.experiments.agent.server import AgentSession, ControlSession, WatchSession
from thesis.utils import wire

CALIB_K = np.array([[350.0, 0, 336.0], [0, 350.0, 188.0], [0, 0, 1]])
CALIB_POSE = np.array([[0, 0, 1, -0.1], [-1, 0, 0, 0.02], [0, -1, 0, 0.3], [0, 0, 0, 1]], dtype=float)
CALIB_XYZ = [[0.2, 0.1, 0.05], [0.35, -0.1, 0.2], [0.3, 0.05, 0.12], [0.25, -0.15, 0.08], [0.4, 0.15, 0.25], [0.22, 0.0, 0.3]]


class FakeHarness:
    """The harness's public methods, enough for the GUI. `hold` makes execute_code block until
    interrupted, like a long motion."""

    def __init__(self):
        self.calls, self.active, self.pending, self.compliant = [], False, None, False
        self.repo_id, self.episodes, self.hold, self.interrupted = None, [], False, threading.Event()
        self.live_log, self.generation = [], 0
        self.judgements = []
        self.saving, self.save_gate = None, None
        self.robot = type("R", (), {"name": "fake_arm"})()
        self.cameras, self.fps = ["front", "wrist"], 30

    def describe(self):
        return {"robot": "fake_arm", "cameras": self.cameras, "fps": 30, "state_names": ["j1.pos", "j1.vel", "j2.pos"],
                "provides": ["control.compliant", "observation.state", "privileged.goal_image.front"], "judge": "client", "record": True,
                "repo_id": self.repo_id, "episode_active": self.active, "pending": self.pending is not None,
                "robot_verdict": None, "pending_frames": None, "compliant": self.compliant, "calibratable": ["front"]}

    def calibration_sample(self, camera):
        """The end effector walks through CALIB_XYZ in front of a camera at CALIB_POSE."""
        self.samples = getattr(self, "samples", -1) + 1
        return {"image": np.full((376, 672, 3), 200, np.uint8), "xyz": list(CALIB_XYZ[self.samples % len(CALIB_XYZ)]),
                "K": CALIB_K.tolist(), "D": [0.0] * 5}

    def save_camera_pose(self, camera, pose, calibrated=""):
        self.saved_pose = (camera, pose, calibrated)
        return {"path": "/rig/configs/calibration/cameras.yaml", "calibrated_cameras": [camera]}

    def datasets(self):
        return ["local/old"]

    def open_dataset(self, repo_id):
        self.repo_id = repo_id
        return self.dataset_info()

    def dataset_info(self):
        if self.repo_id is None:
            return None
        return {"repo_id": self.repo_id, "root": "/x", "fps": 30, "episodes": len(self.episodes),
                "frames": 10 * len(self.episodes), "features": {}, "episode_list": list(self.episodes)}

    def capture(self, camera):
        return {"id": f"cap-{camera}", "camera": camera, "jpeg": gui.jpeg_bytes(np.zeros((4, 4, 3), np.uint8))}

    def pose_by_hand(self, on):
        self.compliant = bool(on)
        return {"compliant": self.compliant}

    def home(self):
        self.calls.append(("home",))
        self.compliant = False
        return {"compliant": False}

    def start_episode(self, directive, goals=None, seed=None, hardware_notes=None, player=None):
        self.calls.append(("start_episode", directive, goals, player))
        self.active, self.generation, self.live_log = True, self.generation + 1, [{"kind": "start", "episode_index": 0,
                                                                                    "directive": directive, "images": []}]
        return {"system": "prompt", "tools": [], "text": "go", "images": [], "episode_index": len(self.episodes)}

    def execute_code(self, code, budget=None, intent=None):
        self.calls.append(("execute_code", code, budget, intent))
        self.live_log.append({"kind": "code", "code": code})
        self.live_log.append({"kind": "result", "output": "ok", "error": None, "status": f"gripper 0.5\n{budget}",
                              "images": [{"label": "front", "jpeg": gui.jpeg_bytes(np.full((24, 32, 3), 60, np.uint8))}]})
        if self.hold:
            self.interrupted.wait(10)
            return {"output": "Interrupted", "error": None, "status": "s", "images": [], "done": False}
        if "done(" in code:
            self.active, self.pending = False, {"robot_verdict": None}
            return {"output": "", "error": None, "status": "s", "images": [], "done": True, "success": True,
                    "summary": "ok", "ended": {"pending": True, "frames": 10, "robot_verdict": None}}
        return {"output": "ok", "error": None, "status": "s", "images": [], "done": False}

    def log_message(self, role, content, reasoning=None):
        self.calls.append(("log_message", role))
        self.live_log.append({"kind": "message", "role": role, "content": content, "reasoning": reasoning})

    def live(self, entries):
        self.live_log.extend(entries)

    def end_episode(self, success=None, summary=None):
        self.calls.append(("end_episode", summary))
        self.active, self.pending = False, {"robot_verdict": None}
        return {"pending": True, "frames": 5, "robot_verdict": None}

    def finish_episode(self, verdict=None, judgement=None):
        self.calls.append(("finish_episode", verdict))
        self.judgements.append(json.loads("".join(judgement)) if judgement else None)
        if self.save_gate is not None:
            self.saving = {"desc": "Map", "n": 300, "total": 1200, "elapsed_s": 1.5}
            self.save_gate.wait(10)
            self.saving = None
        self.pending = None
        self.episodes.append({"index": len(self.episodes), "frames": 10, "task": "t", "verdict": verdict,
                              "player": None, "session": True})
        return {"episode_index": len(self.episodes) - 1, "frames": 10, "verdict": verdict}

    def discard_episode(self):
        self.calls.append(("discard_episode",))
        self.pending = None
        return {"discarded": True}

    def interrupt(self):
        self.calls.append(("interrupt",))
        self.interrupted.set()

    def stop(self):
        return None

    def status(self):
        return "status"

    def watch(self, generation=None, cursor=0, max_side=672):
        fresh = generation != self.generation
        return {"generation": self.generation, "cursor": len(self.live_log), "reset": fresh,
                "entries": self.live_log if fresh else self.live_log[cursor:],
                "frames": {c: np.full((24, 32, 3), 120, np.uint8) for c in self.cameras},
                "state": {"j1.pos": 0.1, "j1.vel": 0.0, "j2.pos": 0.2}, "active": self.active,
                "pending": self.pending is not None, "compliant": self.compliant, "repo_id": self.repo_id,
                "episode_index": len(self.episodes), "saving": self.saving}

    @property
    def controller(self):
        return type("C", (), {"stop": lambda self: None})()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served(tmp_path, monkeypatch):
    harness = FakeHarness()
    server = wire.Server({"agent": lambda body, options: AgentSession(harness, body),
                          "control": lambda body, options: ControlSession(harness, body),
                          "watch": lambda body, options: WatchSession(harness, body)})
    port, ready, stop = free_port(), threading.Event(), threading.Event()
    threading.Thread(target=wire.serve, args=(server,), daemon=True,
                     kwargs={"host": "127.0.0.1", "port": port, "ready": ready, "stop": stop}).start()
    assert ready.wait(10)
    monkeypatch.setattr(gui, "endpoint_ok", lambda backend, endpoint: (True, "fake"))
    app = gui.App(gui.Settings(tmp_path / "gui.json"))
    yield harness, app, f"127.0.0.1:{port}"
    for watcher in app.watchers:
        watcher.close()
    stop.set()


def wait_for(predicate, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class FakeChat:
    def __init__(self, *replies):
        self.replies = list(replies)

    def __call__(self, messages, max_tokens, tools, on_delta=None, on_retry=None):
        code = self.replies.pop(0)
        if on_delta is not None:
            on_delta("reasoning", "thinking")
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "execute_code", "arguments": json.dumps({"intent": f"run {code}", "code": code})}}]},
            "finish_reason": "tool_calls"}], "usage": {"total_tokens": 100}}


def test_an_episode_runs_to_its_verdict_and_into_the_history(served, monkeypatch):
    harness, app, address = served
    monkeypatch.setattr(gui, "ChatClient", lambda *a, **k: FakeChat("x = 1", "done(True)"))
    about = app.connect(address)
    assert about["robot"] == "fake_arm" and app.phase == "idle"
    assert app.settings.data["recent"]["harness"] == [address]
    with pytest.raises(RuntimeError, match="open a dataset"):
        app.start({"directive": "stack"})
    app.open_dataset("local/new")
    assert app.repo_ids["recent"] == ["local/new"] and "local/old" in app.repo_ids["harness"]
    app.capture("wrist")
    with pytest.raises(ValueError, match="renders no goal"):
        app.render_goal("wrist")
    app.render_goal("front")
    app.edit_goals([g["id"] for g in reversed(app.goals)], {app.goals[0]["id"]: "the cup, from the wrist"})
    assert [g["source"] for g in app.goals] == ["render:front", "capture:wrist"]
    app.start({"directive": "stack the cups", "backend": "llama", "model": "qwen4", "endpoint": "http://x/v1"})
    assert wait_for(lambda: app.phase == "verdict")
    start = next(c for c in harness.calls if c[0] == "start_episode")
    assert start[2] == [{"tag": "goal, rendered from front", "render": "front"},
                        {"tag": "the cup, from the wrist", "capture": "cap-wrist"}]
    assert {k: start[3][k] for k in ("backend", "model")} == {"backend": "llama", "model": "qwen4"}
    assert start[3]["run"]["token_budget"] == 65536
    budgets = [c[2] for c in harness.calls if c[0] == "execute_code"]
    assert budgets[0].startswith("turn 1 of at most 60")
    assert [c[3] for c in harness.calls if c[0] == "execute_code"] == ["run x = 1", "run done(True)"]
    app.verdict("success")
    assert ("finish_episode", True) in harness.calls and app.phase == "idle"
    assert app.history[0]["verdict"] == "success" and app.history[0]["episode_index"] == 0
    assert app.dataset["episodes"] == 1 and app.settings.data["recent"]["directive"] == ["stack the cups"]
    with pytest.raises(RuntimeError, match="after an abort"):
        app.phase = "verdict"
        app.verdict("discard")


JUDGEMENT = {"verdict": "failure", "why": "the cup never moved", "feedback": [{"call": 1, "feedback": "look first"}]}


def test_the_judges_output_is_saved_beside_the_persons_verdict(served, monkeypatch):
    harness, app, address = served
    gate = threading.Event()
    monkeypatch.setattr(gui, "ChatClient", lambda *a, **k: FakeChat("done(True)"))
    monkeypatch.setattr(gui, "judge_ended", lambda chat, rec, log: gate.wait(10) and JUDGEMENT)
    app.connect(address)
    app.open_dataset("local/new")
    app.start({"directive": "stack", "backend": "llama"})
    assert wait_for(lambda: app.phase == "verdict") and app.state()["current"]["judging"]
    json.dumps(app.state()["current"])
    clicked = threading.Thread(target=app.verdict, args=("success",), daemon=True)
    clicked.start()
    assert wait_for(lambda: app.phase == "saving") and not harness.judgements, "the save waits for the judge"
    gate.set()
    clicked.join(10)
    assert harness.judgements == [JUDGEMENT] and ("finish_episode", True) in harness.calls
    assert app.history[0]["verdict"] == "success" and app.history[0]["judge"] == "failure"


def test_with_asking_off_episodes_follow_each_other_without_a_person_until_it_is_back_on(served, monkeypatch):
    harness, app, address = served
    monkeypatch.setattr(gui, "ChatClient", lambda *a, **k: FakeChat("done(True)"))

    def judge(chat, rec, log):
        if len(harness.episodes) == 2:
            app.set_advanced({**app.settings.data["advanced"], "ask": True})
        return JUDGEMENT

    monkeypatch.setattr(gui, "judge_ended", judge)
    app.connect(address)
    app.open_dataset("local/new")
    app.start({"directive": "stack", "backend": "llama", "advanced": {"ask": False}})
    assert wait_for(lambda: app.phase == "verdict"), "asking is back on: the page waits for a person again"
    assert [c for c in harness.calls if c[0] == "finish_episode"] == [("finish_episode", None)] * 3
    assert harness.judgements == [JUDGEMENT] * 3


def test_with_asking_off_an_error_stops_the_loop(served, monkeypatch):
    harness, app, address = served

    class Broken:
        def __call__(self, *a, **k):
            raise RuntimeError("server gone")

    monkeypatch.setattr(gui, "ChatClient", lambda *a, **k: Broken())
    app.connect(address)
    app.open_dataset("local/new")
    app.start({"directive": "stack", "backend": "llama", "advanced": {"ask": False}})
    assert wait_for(lambda: app.phase == "verdict")
    assert sum(c[0] == "start_episode" for c in harness.calls) == 1 and "server gone" in app.message


def test_the_page_keeps_answering_and_shows_progress_while_the_episode_saves(served, monkeypatch):
    harness, app, address = served
    monkeypatch.setattr(gui, "ChatClient", lambda *a, **k: FakeChat("done(True)"))
    app.connect(address)
    app.open_dataset("local/new")
    app.start({"directive": "stack", "backend": "llama"})
    assert wait_for(lambda: app.phase == "verdict")
    harness.save_gate = threading.Event()
    clicked = threading.Thread(target=app.verdict, args=("success",), daemon=True)
    clicked.start()
    assert wait_for(lambda: app.state()["phase"] == "saving")
    assert wait_for(lambda: (app.state()["about"] or {}).get("saving", {}) == {"desc": "Map", "n": 300, "total": 1200, "elapsed_s": 1.5})
    with pytest.raises(RuntimeError, match="not now"):
        app.verdict("fail")
    harness.save_gate.set()
    clicked.join(10)
    assert app.phase == "idle" and app.history[0]["verdict"] == "success"
    assert wait_for(lambda: (app.state()["about"] or {}).get("saving") is None)


def test_abort_interrupts_the_running_call_and_offers_discard(served, monkeypatch):
    harness, app, address = served
    harness.hold = True
    monkeypatch.setattr(gui, "ChatClient", lambda *a, **k: FakeChat("move()", "x = 2"))
    app.connect(address)
    app.open_dataset("local/new")
    app.start({"directive": "stack", "backend": "llama"})
    assert wait_for(lambda: any(c[0] == "execute_code" for c in harness.calls))
    app.abort()
    assert wait_for(lambda: app.phase == "abort_choice")
    assert ("interrupt",) in harness.calls and ("end_episode", "aborted") in harness.calls
    app.verdict("discard")
    assert ("discard_episode",) in harness.calls and app.history[0]["verdict"] == "discarded"


def test_the_page_api_serves_state_watch_and_frames(served):
    harness, app, address = served
    port = free_port()
    server = gui.ThreadingHTTPServer(("127.0.0.1", port), gui.make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def post(name, body):
        req = urllib.request.Request(f"{base}/api/{name}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            return json.loads(err.read())

    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "agent evaluation" in page and "__CSS__" not in page and "Roboto Mono" in page
        assert urllib.request.urlopen(base + "/external/RobotoMono-Regular.ttf").status == 200
        assert post("connect", {"harness": address})["ok"]
        assert post("pose", {"on": True})["ok"] and harness.compliant
        bad = post("verdict", {"choice": "success"})
        assert bad["ok"] is False and "not now" in bad["error"]
        state = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert state["about"]["cameras"] == ["front", "wrist"] and state["phase"] == "idle"
        assert wait_for(lambda: app.watchers[0].frame("front") is not None)
        frame = urllib.request.urlopen(base + "/api/frame?camera=front").read()
        assert frame[:2] == b"\xff\xd8"
        watch = json.loads(urllib.request.urlopen(base + "/api/watch?cursor=0").read())
        assert watch["cameras"] == ["front", "wrist"] and watch["samples"][-1][1]["j1.pos"] == 0.1
    finally:
        server.shutdown()


FAKE_CLAUDE = r'''#!PYTHON
import json, sys
from thesis.utils import wire
args = sys.argv
config = json.load(open(args[args.index("--mcp-config") + 1]))["mcpServers"]["robot"]["args"]
address = config[config.index("--server") + 1]
assert "--execute-only" in config and args[args.index("--tools") + 1] == ""
first = json.loads(sys.stdin.readline())
assert first["message"]["content"][0]["text"] == "go"
def out(event):
    print(json.dumps(event), flush=True)
out({"type": "stream_event", "event": {"type": "message_start"}})
out({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Looking."}}})
out({"type": "assistant", "message": {"content": [{"type": "text", "text": "Looking."}]}})
out({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "mcp__robot__execute_code"}],
                                      "usage": {"input_tokens": 50, "output_tokens": 7}}})
session = wire.Session(address, "agent", {"client": "fake-claude"})
session.call("execute_code", "x = 1")
out({"type": "result", "subtype": "success"})
nudge = json.loads(sys.stdin.readline())
assert "done()" in nudge["message"]["content"]
out({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "mcp__robot__execute_code"}]}})
session.call("execute_code", "done(True)")
session.close()
out({"type": "result", "subtype": "success"})
'''


def test_claude_code_plays_through_the_mcp_kind_and_is_nudged(served, tmp_path, monkeypatch):
    import sys

    from thesis.experiments.agent.claude_code import run_claude_episode

    harness, app, address = served
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE_CLAUDE.replace("PYTHON", sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")
    app.connect(address)
    app.open_dataset("local/new")
    rec = run_claude_episode(app.episode_link, app.control, address, "stack", [], model="sonnet",
                             player={"backend": "claude", "model": "sonnet"})
    assert rec["end"] == "done" and rec["calls"] == 2 and rec["context_tokens"] == 57
    assert rec["ended"]["pending"] and harness.pending is not None
    logged = [c for c in harness.calls if c[0] == "log_message"]
    assert logged == [("log_message", "assistant"), ("log_message", "user")]
    assert {"kind": "delta", "style": "content", "text": "Looking."} in harness.live_log


def test_pose_toggles_from_the_live_flags_and_home_holds_the_arm(served):
    harness, app, address = served
    app.connect(address)
    app.pose(True)
    assert wait_for(lambda: app.state()["about"]["compliant"] is True)
    harness.compliant = False
    assert wait_for(lambda: app.state()["about"]["compliant"] is False), "the page follows the harness, not its first describe()"
    app.pose(True)
    app.home()
    assert ("home",) in harness.calls and not harness.compliant
    assert wait_for(lambda: app.state()["about"]["compliant"] is False)


def test_the_calibration_card_clicks_solves_and_saves_on_the_harness(served):
    from thesis.experiments.agent import calibration

    harness, app, address = served
    app.connect(address)
    assert app.state()["about"]["calibratable"] == ["front"]
    for xyz in CALIB_XYZ:
        assert app.calibrate("take", "front")["src"].startswith("data:image/jpeg;base64,")
        app.calibrate("click", "front", *calibration.project(CALIB_POSE, xyz, CALIB_K, np.zeros(5)))
    out = app.calibrate("solve", "front")
    assert "6 points" in out["status"] and "rms 0.0 px" in out["status"]
    assert "/rig/configs/calibration/cameras.yaml" in app.calibrate("save", "front")["message"]
    camera, pose, calibrated = harness.saved_pose
    assert camera == "front" and np.allclose(pose, CALIB_POSE, atol=1e-4) and "6 points" in calibrated


def test_advanced_keeps_only_changes_so_a_new_default_shows(tmp_path):
    import json as _json

    from thesis.experiments.agent.gui import ADVANCED, Settings

    path = tmp_path / "s.json"
    path.write_text(_json.dumps({"advanced": {**ADVANCED, "token_budget": 32768, "max_turns": 40}}))
    s = Settings(path)
    assert s.data["advanced"]["token_budget"] == ADVANCED["token_budget"] and s.data["advanced"]["max_turns"] == 40
    s.set_advanced({"max_turns": 50})
    assert _json.loads(path.read_text())["advanced"] == {"max_turns": 50}


def test_started_goals_are_saved_and_load_again_after_a_restart(served, tmp_path, monkeypatch):
    harness, app, address = served
    monkeypatch.setattr(gui, "ChatClient", lambda *a, **k: FakeChat("done(True)", "done(True)"))
    app.connect(address)
    app.open_dataset("local/new")
    app.capture("wrist")
    app.render_goal("front")
    app.start({"directive": "stack the cups", "backend": "llama", "model": "qwen4", "endpoint": "http://x/v1"})
    assert wait_for(lambda: app.phase == "verdict")
    app.verdict("success")
    shot = harness.capture("wrist")["jpeg"]
    for link in (app.episode_link, app.control, *app.watchers):
        link.close()

    fresh = gui.App(gui.Settings(tmp_path / "gui.json"))
    fresh.connect(address)
    sets = fresh.state()["goal_sets"]
    assert len(sets) == 1 and "capture:wrist, render:front" in sets[0]["label"] and "stack the cups" in sets[0]["label"]
    fresh.load_goal_set(sets[0]["key"])
    assert [g["source"] for g in fresh.goals] == ["capture:wrist", "render:front"]
    fresh.open_dataset("local/new")
    fresh.start({"directive": "stack the cups", "backend": "llama", "model": "qwen4", "endpoint": "http://x/v1"})
    assert wait_for(lambda: fresh.phase == "verdict")
    start = [c for c in harness.calls if c[0] == "start_episode"][-1]
    assert start[2] == [{"tag": "goal, seen from wrist", "jpeg": shot}, {"tag": "goal, rendered from front", "render": "front"}]
    assert len(fresh.settings.goal_sets()) == 1
    for watcher in fresh.watchers:
        watcher.close()


def test_a_system_prompt_past_16_kib_crosses_the_wire():
    from thesis.experiments.agent.api import SYSTEM_PROMPT
    from thesis.utils.wire import LIMITS

    assert LIMITS.max_string_bytes > 2 * len(SYSTEM_PROMPT.encode())
