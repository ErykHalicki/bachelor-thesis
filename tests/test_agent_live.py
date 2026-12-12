"""The live view: the runner's streamed replies, the harness's watch session over the wire,
and the viewer's transcript (no GPU, no sim, no window)."""

import json
import threading
import time

import numpy as np

from thesis.debug.agent_live import Transcript, Watcher
from thesis.experiments.agent.runner import read_stream, run_episode
from thesis.experiments.agent.server import WatchSession
from thesis.utils import wire
from thesis.utils.agent_view import CAM_H, CAM_W, PANEL_W, load_font


def sse(chunks):
    return [f"data: {json.dumps(c)}\n".encode() for c in chunks] + [b"data: [DONE]\n"]


def test_read_stream_assembles_the_reply_and_passes_code_as_it_is_written():
    args = json.dumps({"code": "print('hi')\nx = 1\n"})
    chunks = [{"choices": [{"delta": {"reasoning_content": "let me "}}]},
              {"choices": [{"delta": {"reasoning_content": "look"}}]},
              {"choices": [{"delta": {"content": "ok"}}]},
              {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",
                                                      "function": {"name": "execute_code", "arguments": args[:12]}}]}}]},
              {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[12:]}}]},
                            "finish_reason": "tool_calls"}]},
              {"choices": [], "usage": {"total_tokens": 50, "completion_tokens": 9}, "timings": {"predicted_per_second": 20}}]
    deltas = []
    response = read_stream(sse(chunks), lambda style, text: deltas.append((style, text)))
    msg = response["choices"][0]["message"]
    assert msg["reasoning_content"] == "let me look" and msg["content"] == "ok"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"])["code"] == "print('hi')\nx = 1\n"
    assert msg["tool_calls"][0]["id"] == "c1" and response["choices"][0]["finish_reason"] == "tool_calls"
    assert response["usage"]["total_tokens"] == 50 and response["timings"]["predicted_per_second"] == 20
    assert "".join(t for s, t in deltas if s == "code") == "print('hi')\nx = 1\n"


class Harness:
    def __init__(self):
        self.log = []

    def call(self, method, *args):
        self.log.append((method, args))
        if method == "start_episode":
            return {"text": "task\nstatus", "episode_index": 0, "images": []}
        if method == "execute_code":
            return {"output": "", "error": None, "status": "s", "images": [], "done": True, "success": True,
                    "summary": "ok", "ended": {"task_success": True}}
        return None


def test_streamed_episode_sends_turns_and_deltas_to_live():
    def chat(messages, max_tokens, on_delta=None, on_retry=None):
        on_delta("reasoning", "think")
        on_delta("code", "done(True)")
        return {"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": "think",
                                         "tool_calls": [{"id": "c", "type": "function", "function": {
                                             "name": "execute_code", "arguments": json.dumps({"code": "done(True)"})}}]},
                             "finish_reason": "tool_calls"}], "usage": {"total_tokens": 10}}

    h = Harness()
    rec = run_episode(h, chat, seed=1, stream=True)
    assert rec["end"] == "done_success"
    live = [e for m, args in h.log if m == "live" for e in args[0]]
    assert live[0] == {"kind": "turn"}
    assert {"kind": "delta", "style": "code", "text": "done(True)"} in live


def entries():
    img = np.full((40, 60, 3), 200, np.uint8)
    return [{"kind": "start", "task": "Put the red cube on the green square.\nnotes", "seed": 3,
             "images": [{"label": "goal", "image": img}, {"label": "zed_left", "image": img}]},
            {"kind": "turn"},
            {"kind": "delta", "style": "reasoning", "text": "I should find the cube. " * 30},
            {"kind": "delta", "style": "code", "text": "pts = arm.points('zed_left')\n"},
            {"kind": "message", "role": "assistant", "content": "", "reasoning": "ignored, it streamed"},
            {"kind": "code", "code": "pts = arm.points('zed_left')\n"},
            {"kind": "result", "output": "found", "error": None,
             "images": [{"label": "zed_left [0, 0, 30, 20]", "image": img[:20, :30]}]},
            {"kind": "end", "success": True, "task_success": True, "summary": "placed"}]


def test_transcript_draws_streamed_and_whole_turns():
    font = load_font()
    for streamed in (True, False):
        t = Transcript(font)
        for e in entries():
            if not streamed and e["kind"] in ("turn", "delta"):
                continue
            if not streamed and e["kind"] == "message":
                e = {**e, "reasoning": "whole reasoning"}
            t.apply(e, "place")
        styles = [c[0] for c in t.chunks]
        assert styles.count("image") == 2 and styles.count("code") == 1 and t.turn == 1 and t.state == "SUCCESS"
        assert any("ignored" in str(c[1]) for c in t.chunks) is False
        image = t.render(2 * CAM_H, None)
        assert image.shape == (2 * CAM_H, PANEL_W, 3) and image.mean() > 1


class FakeWatched:
    def __init__(self):
        self.log = entries()

    def watch(self, generation=None, cursor=0, max_side=672):
        fresh = generation != 1
        return {"generation": 1, "cursor": len(self.log), "reset": fresh,
                "entries": self.log if fresh else self.log[cursor:],
                "frames": {"zed_left": np.full((376, 672, 3), 90, np.uint8),
                           "wrist_cam": np.full((240, 320, 3), 30, np.uint8)}}


def test_watcher_reads_a_watch_session_over_the_wire():
    harness = FakeWatched()
    harness.robot, harness.cameras, harness.fps = type("R", (), {"name": "fake"})(), ["zed_left", "wrist_cam"], 30
    server = wire.Server({"watch": lambda body, options: WatchSession(harness, body)})
    ready, stop = threading.Event(), threading.Event()
    with __import__("socket").socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=wire.serve, args=(server,), kwargs={"host": "127.0.0.1", "port": port, "ready": ready,
                                                                "stop": stop}, daemon=True).start()
    ready.wait(10)
    watcher = Watcher("place", f"127.0.0.1:{port}", 0.05, load_font())
    try:
        for _ in range(100):
            if watcher.transcript.state == "SUCCESS" and watcher.frames:
                break
            time.sleep(0.05)
        canvas = watcher.canvas()
    finally:
        watcher.alive = False
        watcher.thread.join(5)
        stop.set()
        time.sleep(0.5)
    assert watcher.transcript.state == "SUCCESS" and watcher.connection is None
    assert canvas.shape == (2 * CAM_H, CAM_W + PANEL_W, 3)
    assert abs(float(canvas[:CAM_H, :CAM_W].mean()) - 90) < 3 and abs(float(canvas[CAM_H:, :CAM_W].mean()) - 30) < 3
