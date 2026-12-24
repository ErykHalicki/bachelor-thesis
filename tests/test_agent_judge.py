"""The judge: an episode's chat laid out as one message with numbered calls, the reply checked,
and its output kept on the episode's last frame, apart from the verdict and the agent's chat."""

import json

import numpy as np
import pytest

from thesis.datasets.agent_transcripts import build_episode
from thesis.experiments.agent import judge, runner

JUDGEMENT = {"verdict": "failure", "why": "the cup is on its side", "feedback": [{"call": 2, "feedback": "go lower"}]}


def call(code, intent=None):
    arguments = {"code": code} if intent is None else {"intent": intent, "code": code}
    return [{"id": "c", "type": "function", "function": {"name": "execute_code", "arguments": json.dumps(arguments)}}]


def live_chat():
    """The messages the runner holds after two calls and a text-only reply between them."""
    return [{"role": "system", "content": "the rules"},
            {"role": "user", "content": [{"type": "text", "text": "Directive: lift"},
                                         *runner.image_parts([{"label": "cam", "jpeg": b"first"}])]},
            {"role": "assistant", "content": "", "reasoning_content": "I look", "tool_calls": call("x = 1", "Goal: see")},
            {"role": "tool", "content": "one"},
            {"role": "user", "content": runner.image_parts([{"label": "cam", "jpeg": b"second"}])},
            {"role": "assistant", "content": "hmm"},
            {"role": "user", "content": runner.NUDGE},
            {"role": "assistant", "content": "", "tool_calls": call("done(True)")},
            {"role": "tool", "content": "two"}]


def recorded_chat():
    """The same episode as the harness records it, read back from its transcript rows."""
    images = {"a": b"first", "b": b"second"}
    rows = [{"role": "system", "content": "the rules"},
            {"role": "user", "content": json.dumps({"text": "Directive: lift", "images": [{"label": "cam", "path": "a"}]})},
            {"role": "assistant", "content": "<think>\nI look\n</think>\n\n"},
            {"role": "assistant", "content": None, "tool_calls": call("x = 1", "Goal: see")},
            {"role": "tool", "content": json.dumps({"output": "one", "shown": [{"label": "cam", "path": "b"}]})},
            {"role": "assistant", "content": "hmm"},
            {"role": "user", "content": runner.NUDGE},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": None, "tool_calls": call("done(True)")},
            {"role": "tool", "content": json.dumps({"output": "two", "done": {"success": True}})},
            {"role": "judge", "content": json.dumps(JUDGEMENT)}]
    return build_episode([(0, rows)], 5, stored=images.get)


def texts(parts):
    return "\n".join(p["text"] for p in parts if p["type"] == "text")


def test_a_live_episode_and_its_recording_read_the_same_to_the_judge():
    built = recorded_chat()
    views = [{"label": "cam", "jpeg": b"last"}]
    live, n = judge.flatten_episode(live_chat(), views, True)
    recorded, m = judge.flatten_episode(built["messages"], views, built["claimed"])
    assert live == recorded and n == m == 2
    text = texts(live)
    assert text.index("=== Call 1 ===") < text.index("I look") < text.index("Goal: see") < text.index("x = 1") \
        < text.index("Result of call 1") < text.index("A reply without a call") < text.index("=== Call 2 ===") \
        < text.index("claiming success")
    assert sum(p["type"] == "image_url" for p in live) == 3


def test_the_judges_row_is_not_part_of_the_agents_chat():
    built = recorded_chat()
    assert "on its side" not in json.dumps(built["messages"], default=str)
    assert len(built["turns"]) == 3 and built["claimed"] is True


def test_an_episode_that_never_called_done_says_so():
    assert "stopped before the agent called done()" in texts(judge.flatten_episode(live_chat(), (), None)[0])


@pytest.mark.parametrize("reply, error", [
    ("I think it failed", "no JSON"), ('{"verdict": "maybe"}', "must be one of"),
    ('{"verdict": "failure", "why": "", "feedback": [{"call": 3, "feedback": "x"}]}', "calls 1 to 2")])
def test_a_reply_that_is_not_a_judgement_is_refused(reply, error):
    with pytest.raises(ValueError, match=error):
        judge.parse_judgement(reply, 2)


class FakeChat:
    backend, model = "llama", "m"

    def __init__(self, reply, finish="stop"):
        self.reply, self.finish = reply, finish

    def identity(self):
        return {"weights": "w-1"}

    def __call__(self, messages, max_tokens, tools=None, extra=None):
        self.messages, self.tools, self.extra = messages, tools, extra
        return {"choices": [{"message": {"content": self.reply, "reasoning_content": "hm"}, "finish_reason": self.finish}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 3}}


def test_one_call_without_tools_gives_the_verdict_and_feedback_per_call():
    chat = FakeChat(json.dumps(JUDGEMENT))
    out = judge.judge_episode(chat, live_chat(), (), True)
    assert {k: out[k] for k in JUDGEMENT} == JUDGEMENT and out["judge"]["weights"] == "w-1"
    assert chat.tools is None and [m["role"] for m in chat.messages] == ["system", "user"]
    assert "execute_code" not in chat.extra["reasoning_budget_message"]
    with pytest.raises(ValueError, match="cut off"):
        judge.judge_episode(FakeChat("{", "length"), live_chat())


def test_a_failed_judge_does_not_lose_the_episode():
    rec, said = {"messages": live_chat(), "success_claimed": None, "ended": {}}, []
    assert runner.judge_ended(FakeChat("no"), rec, said.append) is None
    assert "no JSON" in rec["judge_error"] and said


class CliHarness:
    """A harness for the command line: every episode ends at once, waiting for its verdict."""

    def __init__(self, address=None):
        self.saved = []

    def call(self, method, *args):
        if method == "describe":
            return {"judge": "client", "record": True, "provides": []}
        if method == "finish_episode":
            self.saved.append(args)
            return {"episode_index": len(self.saved) - 1}


def run_cli(monkeypatch, *flags, answers=()):
    harness, answers = CliHarness(), list(answers)
    monkeypatch.setattr(runner, "_Harness", lambda address: harness)
    monkeypatch.setattr(runner, "run_episode", lambda *a, **k: {
        "messages": live_chat(), "success_claimed": True, "ended": {"pending": True, "views": []}, "robot_verdict": None,
        "end": "done_success", "calls": 2, "context_tokens": 1, "wall_s": 1})
    monkeypatch.setattr(runner, "judge_ended", lambda chat, rec, log: JUDGEMENT)
    monkeypatch.setattr("builtins.input", lambda prompt: answers.pop(0))
    runner.main(["--repo-id", "local/x", "--directive", "lift", "--episodes", "2", *flags])
    return [(args[0], json.loads("".join(args[1])) if args[1] else None) for args in harness.saved]


def test_the_command_line_asks_the_person_and_keeps_the_judge_apart(monkeypatch):
    assert run_cli(monkeypatch, answers=["y", "", "n"]) == [(True, JUDGEMENT), (False, JUDGEMENT)]


def test_no_ask_never_waits_for_a_person(monkeypatch):
    assert run_cli(monkeypatch, "--no-ask") == [(None, JUDGEMENT)] * 2
    assert run_cli(monkeypatch, "--no-ask", "--no-judge") == [(None, None)] * 2


def test_the_judgement_is_recorded_on_the_episodes_last_frame(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from thesis.datasets.agent_transcripts import _Root
    from thesis.experiments.agent.controller import EVENTS_FEATURE, OUTCOME_FEATURES, Controller

    features = {"observation.state": {"dtype": "float32", "shape": (1,), "names": ["a.pos"]}, "language_events": EVENTS_FEATURE, **OUTCOME_FEATURES}
    recorder = LeRobotDataset.create("local/ds", 10, root=tmp_path / "ds", robot_type="fake", features=features, use_videos=False)

    def row(role, content):
        return {"role": role, "content": content, "style": None, "camera": None, "tool_calls": None}

    for i in range(3):
        recorder.add_frame({"observation.state": np.zeros(1, np.float32), "task": "t", "next.done": np.array([False]),
                            "next.success": np.array([False]), "language_events": [row("tool", "{}")] if i == 2 else []})
    controller = Controller.__new__(Controller)
    controller.recorder, controller.outcome = recorder, True
    controller.save_recording(None, [row("judge", json.dumps(JUDGEMENT))])
    recorder.finalize()
    data = _Root(tmp_path / "ds")
    events = [e for _, e in data.episodes[0]]
    assert [r["role"] for r in events[-1]] == ["tool", "judge"] and not events[0] and not events[1]
    assert json.loads(events[-1][-1]["content"]) == JUDGEMENT
    assert data.outcomes == {}, "the judge's verdict is never next.success"
