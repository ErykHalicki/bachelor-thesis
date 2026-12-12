"""The agent runner's turn rules against a fake model and a fake harness (no GPU, no sim)."""

import json

import numpy as np

from thesis.experiments.agent.runner import NUDGE, run_episode


class FakeHarness:
    def __init__(self, done_on=None):
        self.log, self.done_on, self.active = [], done_on, False

    def call(self, method, *args):
        self.log.append((method, args))
        if method == "start_episode":
            self.active = True
            return {"text": "Put the red cube on the green square.\nstatus", "episode_index": 0,
                    "images": [{"label": "goal", "image": np.zeros((4, 4, 3), np.uint8)}]}
        if method == "execute_code":
            code = args[0]
            if self.done_on and self.done_on in code:
                self.active = False
                return {"output": "", "error": None, "status": "s", "images": [], "done": True, "success": True,
                        "summary": "ok", "ended": {"task_success": True, "frames": 90}}
            return {"output": "printed", "error": None, "status": "s", "done": False,
                    "images": [{"label": "zed_left", "image": np.zeros((4, 4, 3), np.uint8)}]}
        if method == "end_episode":
            self.active = False
            return {"frames": 10, "task_success": False}
        return None


def reply(content="", reasoning=None, code=None, total=100, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if code is not None:
        msg["tool_calls"] = [{"id": "c1", "type": "function",
                              "function": {"name": "execute_code", "arguments": json.dumps({"code": code})}}]
    return {"choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"total_tokens": total, "prompt_tokens": total - 10, "completion_tokens": 10}}


class FakeChat:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, max_tokens):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.replies.pop(0)


def test_call_then_done_logs_reasoning_before_each_call_and_keeps_context():
    h = FakeHarness(done_on="done(")
    chat = FakeChat([reply("look", "think 1", code="show('zed_left')", total=200),
                     reply("", "think 2", code="done(True)", total=400)])
    rec = run_episode(h, chat, seed=3)
    assert rec["end"] == "done_success" and rec["task_success"] is True and rec["calls"] == 2
    methods = [m for m, _ in h.log]
    assert methods == ["start_episode", "log_message", "execute_code", "log_message", "execute_code"]
    assert h.log[0][1][2] == 3
    assert h.log[1][1] == ("assistant", ["look"], ["think 1"])
    second = chat.seen[1]
    assert second[2]["reasoning_content"] == "think 1" and second[2]["tool_calls"][0]["id"] == "c1"
    assert second[3]["role"] == "tool" and "printed" in second[3]["content"]
    assert second[4]["role"] == "user" and second[4]["content"][1]["type"] == "image_url"
    assert chat.seen[0] == second[:2]


def test_text_only_nudges_then_limit_ends_as_failure():
    h = FakeHarness()
    chat = FakeChat([reply("hmm"), reply("still"), reply("again")])
    rec = run_episode(h, chat, max_text_only=3)
    assert rec["end"] == "text_only_limit" and rec["text_only"] == 3
    nudges = [a for m, a in h.log if m == "log_message" and a[0] == "user"]
    assert nudges == [("user", NUDGE)] * 2
    assert h.log[-1] == ("end_episode", (False, "text_only_limit"))
    assert chat.seen[1][-1] == {"role": "user", "content": NUDGE}


def test_a_call_resets_the_text_only_count():
    h = FakeHarness(done_on="done(")
    chat = FakeChat([reply("a"), reply("b"), reply(code="x = 1"), reply("c"), reply("d"), reply(code="done(False)")])
    rec = run_episode(h, chat, max_text_only=3)
    assert rec["end"] == "done_success" and rec["text_only"] == 4


def test_token_budget_ends_as_timeout():
    h = FakeHarness()
    chat = FakeChat([reply(code="x = 1", total=900), reply(code="x = 2", total=1900)])
    rec = run_episode(h, chat, token_budget=2000)
    assert rec["end"] == "token_budget" and rec["calls"] == 2
    assert h.log[-1] == ("end_episode", (False, "token_budget"))


def test_errors_end_the_episode_without_a_verdict():
    class Broken(FakeChat):
        def __call__(self, messages, max_tokens):
            raise RuntimeError("server gone")

    h = FakeHarness()
    rec = run_episode(h, Broken([]))
    assert rec["end"] == "error" and h.log[-1] == ("end_episode", (None, "error"))


def test_long_reasoning_goes_in_pieces_under_the_wire_cap():
    h = FakeHarness(done_on="done(")
    chat = FakeChat([reply("", "x" * 20000, code="done(True)")])
    run_episode(h, chat)
    sent = h.log[1][1][2]
    assert "".join(sent) == "x" * 20000 and max(len(p) for p in sent) <= 3000
