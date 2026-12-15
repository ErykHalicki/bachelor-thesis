"""The agent runner's turn rules against a fake model and a fake harness (no GPU, no sim)."""

import base64
import json

import pytest

from thesis.experiments.agent.runner import (
    NUDGE,
    ChatClient,
    budget_line,
    parse_goal,
    read_stream,
    run_episode,
)


class FakeHarness:
    def __init__(self, done_on=None):
        self.log, self.done_on, self.active = [], done_on, False

    def call(self, method, *args):
        self.log.append((method, args))
        if method == "start_episode":
            self.active = True
            return {"system": "the harness's prompt", "tools": [{"type": "function", "function": {"name": "execute_code"}}],
                    "text": "status", "episode_index": 0, "images": [{"label": "goal", "jpeg": b"goal-bytes"}]}
        if method == "execute_code":
            code = args[0]
            if self.done_on and self.done_on in code:
                self.active = False
                return {"output": "", "error": None, "status": "s", "images": [], "done": True, "success": True,
                        "summary": "ok", "ended": {"pending": True, "frames": 90, "robot_verdict": None}}
            return {"output": "printed", "error": None, "status": "s", "done": False,
                    "images": [{"label": "zed_left", "jpeg": b"view-bytes"}]}
        if method == "end_episode":
            self.active = False
            return {"pending": True, "frames": 10, "robot_verdict": None}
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

    def __call__(self, messages, max_tokens, tools):
        self.seen.append(json.loads(json.dumps(messages)))
        self.tools = tools
        return self.replies.pop(0)


def test_call_then_done_logs_reasoning_before_each_call_and_keeps_context():
    h = FakeHarness(done_on="done(")
    chat = FakeChat([reply("look", "think 1", code="show('zed_left')", total=200),
                     reply("", "think 2", code="done(True)", total=400)])
    goals = [{"tag": "the goal", "render": "zed_left"}]
    rec = run_episode(h, chat, "do it", goals, seed=3, player={"model": "m"})
    assert rec["end"] == "done_success" and rec["ended"]["pending"] and rec["robot_verdict"] is None and rec["calls"] == 2
    methods = [m for m, _ in h.log]
    assert methods == ["start_episode", "log_message", "execute_code", "log_message", "execute_code"]
    assert h.log[0][1] == ("do it", goals, 3, None, {"model": "m", "run": {
        "token_budget": 65536, "max_turns": 60, "max_text_only": 3, "max_reply_tokens": 8192}})
    assert h.log[2][1][1] == budget_line(1, 60, 200, 65536) == "turn 1 of at most 60 | context 200 of at most 65,536 tokens"
    assert chat.seen[0][0] == {"role": "system", "content": "the harness's prompt"}, "the harness's prompt, not a copy"
    assert chat.tools[0]["function"]["name"] == "execute_code"
    assert h.log[1][1] == ("assistant", ["look"], ["think 1"])
    second = chat.seen[1]
    assert second[2]["reasoning_content"] == "think 1" and second[2]["tool_calls"][0]["id"] == "c1"
    assert second[3]["role"] == "tool" and "printed" in second[3]["content"]
    assert second[4]["role"] == "user" and second[4]["content"][0]["text"] == "[zed_left]"
    url = second[4]["content"][1]["image_url"]["url"]
    assert base64.b64decode(url.removeprefix("data:image/jpeg;base64,")) == b"view-bytes", "the harness's bytes, unchanged"
    assert chat.seen[0] == second[:2]


def test_text_only_nudges_then_limit_ends_as_failure():
    h = FakeHarness()
    chat = FakeChat([reply("hmm"), reply("still"), reply("again")])
    rec = run_episode(h, chat, "do it", max_text_only=3)
    assert rec["end"] == "text_only_limit" and rec["text_only"] == 3
    nudges = [a for m, a in h.log if m == "log_message" and a[0] == "user"]
    assert nudges == [("user", NUDGE)] * 2
    assert h.log[-1] == ("end_episode", (None, "text_only_limit"))
    assert chat.seen[1][-1] == {"role": "user", "content": NUDGE}


def test_a_call_resets_the_text_only_count():
    h = FakeHarness(done_on="done(")
    chat = FakeChat([reply("a"), reply("b"), reply(code="x = 1"), reply("c"), reply("d"), reply(code="done(False)")])
    rec = run_episode(h, chat, "do it", max_text_only=3)
    assert rec["end"] == "done_success" and rec["text_only"] == 4


def test_token_budget_ends_as_timeout():
    h = FakeHarness()
    chat = FakeChat([reply(code="x = 1", total=900), reply(code="x = 2", total=1900)])
    rec = run_episode(h, chat, "do it", token_budget=2000)
    assert rec["end"] == "token_budget" and rec["calls"] == 2
    assert h.log[-1] == ("end_episode", (None, "token_budget"))


def test_errors_end_the_episode_without_a_verdict():
    class Broken(FakeChat):
        def __call__(self, messages, max_tokens, tools):
            raise RuntimeError("server gone")

    h = FakeHarness()
    rec = run_episode(h, Broken([]), "do it")
    assert rec["end"] == "error" and h.log[-1] == ("end_episode", (None, "error"))


def test_long_reasoning_goes_in_pieces_under_the_wire_cap():
    h = FakeHarness(done_on="done(")
    chat = FakeChat([reply("", "x" * 20000, code="done(True)")])
    run_episode(h, chat, "do it")
    sent = h.log[1][1][2]
    assert "".join(sent) == "x" * 20000 and max(len(p) for p in sent) <= 3000


def test_should_stop_aborts_between_turns_and_leaves_the_episode_pending():
    h = FakeHarness()
    calls = []
    chat = FakeChat([reply(code="x = 1"), reply(code="x = 2")])
    rec = run_episode(h, chat, "do it", should_stop=lambda: len(calls) > 0 or bool(calls.append(1)))
    assert rec["end"] == "aborted" and rec["calls"] == 1 and "error" not in rec
    assert h.log[-1] == ("end_episode", (None, "aborted")) and rec["ended"]["pending"]


def test_should_stop_aborts_a_streaming_reply():
    stop = []

    def chat(messages, max_tokens, tools, on_delta=None, on_retry=None):
        on_delta("reasoning", "thinking")
        stop.append(1)
        on_delta("reasoning", "more")
        raise AssertionError("not reached")

    h = FakeHarness()
    rec = run_episode(h, chat, "do it", stream=True, should_stop=lambda: bool(stop))
    assert rec["end"] == "aborted" and h.log[-1][0] == "end_episode"


def test_read_stream_takes_openrouter_reasoning():
    import json as _json

    lines = [f"data: {_json.dumps(c)}\n".encode() for c in (
        {"choices": [{"delta": {"reasoning": "hmm "}}]},
        {"choices": [{"delta": {"reasoning": "ok"}, "finish_reason": "stop"}]})] + [b"data: [DONE]\n"]
    seen = []
    out = read_stream(lines, lambda style, text: seen.append((style, text)))
    assert out["choices"][0]["message"]["reasoning_content"] == "hmm ok" and seen[0] == ("reasoning", "hmm ")


def test_chat_client_sends_the_effort_its_backend_takes(monkeypatch):
    import urllib.request

    sent = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"role": "assistant", "content": "", "reasoning": "r"}}]}).encode()

    def urlopen(request, timeout=None):
        sent.append((request.full_url, dict(request.header_items()), json.loads(request.data)))
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    ChatClient("http://x/v1", "qwen4")([], 10, [])
    out = ChatClient(None, "some/model", backend="openrouter", api_key="k")([], 10, [])
    (url1, h1, b1), (url2, h2, b2) = sent
    assert b1["chat_template_kwargs"] == {"reasoning_effort": "low"} and "Authorization" not in h1
    assert url2 == "https://openrouter.ai/api/v1/chat/completions" and h2["Authorization"] == "Bearer k"
    assert b2["reasoning"] == {"effort": "low"} and "chat_template_kwargs" not in b2
    assert out["choices"][0]["message"]["reasoning_content"] == "r"


def test_parse_goal(tmp_path):
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "g.png")
    assert parse_goal("render:zed_left") == {"tag": "goal, seen from zed_left", "render": "zed_left"}
    assert parse_goal("camera:wrist=the cup, from above") == {"tag": "the cup, from above", "camera": "wrist"}
    assert parse_goal(f"{tmp_path}/g.png")["file"].endswith("g.png")
    with pytest.raises(SystemExit):
        parse_goal("nowhere.png")


SHA = {"gguf": "a" * 64, "mmproj": "b" * 64, "lora": "c" * 64}


def fake_server(monkeypatch, tags, adapters=()):
    from thesis.experiments.agent import runner

    state = {"tags": list(tags), "adapters": [dict(a) for a in adapters]}

    def get(url, timeout=10):
        if url.endswith("/props"):
            return {"build_info": "b1", "model_alias": "qwen4", "model_path": "/m/x.gguf", "model_ftype": "Q4_K",
                    "default_generation_settings": {"n_ctx": 65536}}
        if url.endswith("/models"):
            return {"data": [{"id": "qwen4", "tags": state["tags"]}]}
        if url.endswith("/lora-adapters"):
            return state["adapters"]
        raise AssertionError(url)

    monkeypatch.setattr(runner, "_get_json", get)
    return state


def test_server_identity_names_the_weights_by_hash_and_the_lora_scale_counts(monkeypatch):
    from thesis.experiments.agent.runner import server_identity

    state = fake_server(monkeypatch, [f"gguf={SHA['gguf']}", f"mmproj={SHA['mmproj']}", "mmproj_file=mm.gguf",
                                      f"lora={SHA['lora']}", "think=1024"],
                        [{"id": 0, "path": "/a/lora.gguf", "scale": 1.0}])
    one = server_identity("http://h:8093/v1")
    assert one["gguf_sha256"] == SHA["gguf"] and one["think_budget"] == 1024 and one["n_ctx"] == 65536
    assert one["lora"] == [{"path": "/a/lora.gguf", "scale": 1.0, "sha256": SHA["lora"]}]
    assert one["weights"].startswith("w-") and len(one["weights"]) == 18
    state["adapters"][0]["scale"] = 0.0
    off = server_identity("http://h:8093/v1")
    state["adapters"], state["tags"] = [], [t for t in state["tags"] if not t.startswith("lora=")]
    base = server_identity("http://h:8093/v1")
    assert off["weights"] == base["weights"] != one["weights"]


def test_a_server_without_weight_hashes_is_refused(monkeypatch):
    from thesis.experiments.agent.runner import server_identity

    fake_server(monkeypatch, [])
    with pytest.raises(RuntimeError, match="gguf= tag"):
        server_identity("http://h:8093/v1")
    fake_server(monkeypatch, [f"gguf={SHA['gguf']}"], [{"id": 0, "path": "/a.gguf", "scale": 1.0}])
    with pytest.raises(RuntimeError, match="LoRA"):
        server_identity("http://h:8093/v1")


def test_the_episode_records_its_weights_and_ends_if_they_change(monkeypatch):
    state = fake_server(monkeypatch, [f"gguf={SHA['gguf']}"])
    chat = ChatClient("http://h:8093/v1", "qwen4")
    replies = [reply("", "t", code="print(1)", total=200), reply("", "t", code="print(2)", total=300)]

    def answer(messages, max_tokens, tools, **kw):
        state["tags"] = [f"gguf={'d' * 64}"]
        return replies.pop(0)

    monkeypatch.setattr(ChatClient, "__call__", lambda self, *a, **kw: answer(*a, **kw))
    h = FakeHarness()
    rec = run_episode(h, chat, "do it", player={"backend": "llama", "model": "qwen4"})
    player = h.log[0][1][4]
    assert player["identity"]["gguf_sha256"] == SHA["gguf"] and player["weights"] == rec["weights"]
    assert player["run"]["reasoning_effort"] == "low" and player["run"]["token_budget"] == 65536
    assert rec["end"] == "error" and "changed mid-episode" in rec["error"]
    changed = [json.loads(a[1]) for m, a in h.log if m == "log_message" and a[0] == "player"]
    assert changed[0]["weights_changed"]["to"]["gguf_sha256"] == "d" * 64
