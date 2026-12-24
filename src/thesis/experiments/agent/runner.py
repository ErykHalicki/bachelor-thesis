"""The agent runner: a model behind an OpenAI-compatible endpoint (llama-server, or OpenRouter)
plays episodes on the harness server, through the same `agent` session the MCP client and
the REPL use (api.py is the contract). The GUI (gui.py, scripts/agent/run_evaluation_gui.sh)
runs episodes through the same run_episode; this command line is for batches.

    python -m thesis.experiments.agent.runner --harness 100.66.100.89:8765 \
        --endpoint http://100.102.68.50:8093/v1 --repo-id local/agent_real --episodes 3 \
        --directive "Put the orange block in the bowl."
    python -m thesis.experiments.agent.runner --harness localhost:8765 --repo-id local/genesis_stack \
        --endpoint http://127.0.0.1:8093/v1 --model qwen4 --seeds 0 1 2 \
        --directive "Make the scene look like the goal image." --goal render:zed_left

--episodes N (default 1) runs N episodes; --seeds runs one per seed instead, each redrawing
the scene from it, on a robot that can (privileged.reseed, e.g. Genesis). Between episodes
on a robot that does not reset itself, the runner waits for ENTER once the scene is reset.
Each episode's verdict is the robot's own where it has one (privileged.task_success),
otherwise asked here: success, failure, skip (saved without a verdict) or discard. The model
also judges each episode (judge.py; --no-judge turns it off): its verdict and feedback are
printed once the person has answered and saved in the transcript, apart from next.success.
With --no-ask nobody is asked anything, for autonomous practice.

Per episode: start_episode(directive, goals, seed, player), whose reply carries the system
prompt and tool schema to send (the harness's, exactly as it records them), then per model
turn log_message("assistant", content, reasoning) and, if the turn called the tool,
execute_code with the budget line (turn and context against their limits). The turn rules
(docs/agent-rl-plan.md, Agent):
  - a call that does not run done(): its result goes back (a tool message, then the show()n
    views as a user message) and the model continues;
  - a text-only reply: the nudge goes back as a user message; `max_text_only` in a row end
    the episode as a failure;
  - done(): ends the episode;
  - the context is append-only, reasoning included (sent back as `reasoning_content`, which
    llama.cpp's template keeps), and an episode whose context reaches `token_budget` ends
    as a timeout.
`player` is recorded with the transcript (never shown to the model): the caller's
{backend, model}, plus `identity` (the chat client's identity(): for a llama-server the
content hashes of the GGUF, mmproj and each LoRA with its live scale, server_identity), its
short id `weights`, and `run` (reasoning effort, sampling, the token, turn and reply limits).
Before every turn the server's identity is read again; if the weights changed the episode
ends as an error with a `player` row naming both.
The reasoning effort is always REASONING_EFFORT (low). The request shape (native tool
calling, one tool, parallel calls off, sampling overrides, retries on 429/5xx) follows
DeformGuava's NativeTools / OpenAICompatProvider.

With `--stream` the reply is requested as a stream and its pieces (reasoning, text, the code
as it is written) are passed to the harness's `live()` a few times a second, for a watcher
(the GUI); the reply the model gets back and the transcript are the same.

Everything about an episode is in the harness's dataset: the transcript, every image the
model got, and its verdict (next.success). The runner only prints a line per episode to its
log: how it ended, the verdict, calls, context tokens and wall-clock.
"""

import argparse
import base64
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

NUDGE = "The task isn't marked complete. Call `done()` when finished, otherwise continue."
RETRY_STATUSES = {429, 500, 502, 503, 504}


def image_parts(items):
    """The harness's images as chat content, each a label then the harness's own JPEG bytes,
    unchanged: the model gets exactly the bytes the harness recorded."""
    parts = []
    for item in items or []:
        url = "data:image/jpeg;base64," + base64.b64encode(bytes(item["jpeg"])).decode()
        parts += [{"type": "text", "text": f"[{item['label']}]"}, {"type": "image_url", "image_url": {"url": url}}]
    return parts


def pieces(text, size=3000):
    """`text` as a list of pieces under the wire's 16 KB string cap (None stays None)."""
    if not text:
        return text or None
    return [text[i:i + size] for i in range(0, len(text), size)]


def result_text(result):
    """What the model sees of one execute_code result (as the MCP client and the transcript
    dataset build it): output, error, status. Never the privileged outcome or timings."""
    parts = []
    if result.get("output"):
        parts.append(str(result["output"]))
    if result.get("error"):
        parts.append(f"Error:\n{result['error']}")
    if result.get("status"):
        parts.append(str(result["status"]))
    return "\n".join(parts)


def partial_string(args, key="code"):
    """The value of `key` decoded from the start of a JSON object still being written
    (`{"code": "print(1)\\nx = ` gives 'print(1)\nx = '); "" before the value starts."""
    match = re.search(r'"%s"\s*:\s*"' % re.escape(key), args)
    if not match:
        return ""
    out, i, text = [], match.end(), args
    while i < len(text):
        char = text[i]
        if char == '"':
            break
        if char != "\\":
            out.append(char)
            i += 1
            continue
        if i + 1 >= len(text):
            break
        code = text[i + 1]
        if code == "u":
            if i + 6 > len(text):
                break
            out.append(chr(int(text[i + 2:i + 6], 16)))
            i += 6
            continue
        out.append({"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}.get(code, code))
        i += 2
    return "".join(out)


def read_stream(resp, on_delta):
    """An OpenAI chat-completion stream read into the non-streamed response's shape, with
    `on_delta(style, text)` called for each piece of reasoning, text, intent and code."""
    content, reasoning, calls, finish, usage, timings = [], [], {}, None, None, None
    sent_code = sent_intent = 0
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        usage = chunk.get("usage") or usage
        timings = chunk.get("timings") or timings
        for choice in chunk.get("choices") or []:
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if thought:
                reasoning.append(thought)
                on_delta("reasoning", thought)
            if delta.get("content"):
                content.append(delta["content"])
                on_delta("content", delta["content"])
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(call.get("index", 0), {"id": None, "type": "function",
                                                               "function": {"name": "", "arguments": ""}})
                slot["id"] = call.get("id") or slot["id"]
                function = call.get("function") or {}
                slot["function"]["name"] += function.get("name") or ""
                slot["function"]["arguments"] += function.get("arguments") or ""
                if slot["function"]["name"] == "execute_code":
                    intent = partial_string(slot["function"]["arguments"], "intent")
                    if len(intent) > sent_intent:
                        on_delta("intent", intent[sent_intent:])
                        sent_intent = len(intent)
                    code = partial_string(slot["function"]["arguments"])
                    if len(code) > sent_code:
                        on_delta("code", code[sent_code:])
                        sent_code = len(code)
    message = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [calls[k] for k in sorted(calls)]
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage or {}, "timings": timings or {}}


OPENROUTER_URL = "https://openrouter.ai/api/v1"
REASONING_EFFORT = "low"


def openrouter_key():
    """The OpenRouter API key: env OPENROUTER_API_KEY, else ~/.config/thesis/openrouter_key."""
    import os
    from pathlib import Path

    key = os.environ.get("OPENROUTER_API_KEY")
    path = Path.home() / ".config" / "thesis" / "openrouter_key"
    if not key and path.is_file():
        key = path.read_text().strip()
    if not key:
        raise RuntimeError("no OpenRouter key: set OPENROUTER_API_KEY or write it to ~/.config/thesis/openrouter_key")
    return key


def _get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def weights_id(identity):
    """A short id for the weights an identity names: w- and 16 hex of the sha256 over the
    GGUF's, the mmproj's and each LoRA's hash with its scale (an adapter at scale 0 is off)."""
    parts = [identity.get("gguf_sha256"), identity.get("mmproj_sha256"),
             *sorted(f"{a['sha256']}@{float(a['scale']):g}" for a in identity.get("lora") or [] if float(a["scale"]))]
    return "w-" + hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def server_identity(endpoint):
    """What a llama-server at `endpoint` (…/v1) is serving, from /props, /v1/models and
    /lora-adapters: its build, alias, GGUF path and type, context size, and the content
    hashes agent_servers.sbatch tagged it with (scripts/weight_tags.py), each LoRA with its
    path, live scale and hash, and `weights`, weights_id() of them. Raises when the server has
    no gguf hash tag, so no episode is recorded with weights it cannot name."""
    v1 = endpoint.rstrip("/")
    base = v1.removesuffix("/v1")
    props = _get_json(f"{base}/props")
    models = (_get_json(f"{v1}/models").get("data") or [{}])[0]
    adapters = _get_json(f"{base}/lora-adapters") or []
    tags = {}
    for tag in models.get("tags") or []:
        key, _, value = str(tag).partition("=")
        tags.setdefault(key, []).append(value)
    if not tags.get("gguf"):
        raise RuntimeError(f"the model server at {endpoint} does not report its weights' hashes (no gguf= tag): start "
                           "it with agent_servers.sbatch or agent_eval.sbatch, which tag it (scripts/weight_tags.py)")
    lora_hashes = tags.get("lora") or []
    if len(lora_hashes) != len(adapters):
        raise RuntimeError(f"the model server has {len(adapters)} LoRA adapters but {len(lora_hashes)} lora= hash tags")
    identity = {
        "server": "llama.cpp", "build": props.get("build_info"), "alias": props.get("model_alias"),
        "model_path": props.get("model_path"), "model_ftype": props.get("model_ftype"),
        "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
        "gguf_sha256": tags["gguf"][0], "mmproj_sha256": (tags.get("mmproj") or [None])[0],
        "mmproj_file": (tags.get("mmproj_file") or [None])[0],
        "think_budget": int(tags["think"][0]) if tags.get("think") else None,
        "lora": [{"path": a.get("path"), "scale": float(a.get("scale", 0)), "sha256": h}
                 for a, h in zip(sorted(adapters, key=lambda a: a.get("id", 0)), lora_hashes)],
    }
    identity["weights"] = weights_id(identity)
    return identity


class Aborted(Exception):
    """The client stopped the episode (run_episode's `should_stop`)."""


class ChatClient:
    """POST /chat/completions, with the one tool when given it, retrying transient HTTP errors. With
    `on_delta` the reply is streamed and its pieces passed on as they come.

    `backend` "llama" is a llama-server (the Qwen4 GGUF): the reasoning effort goes in as its
    chat template's own kwarg, always REASONING_EFFORT. "openrouter" is OpenRouter's
    OpenAI-compatible API (`endpoint` defaults to it), with the key from openrouter_key() and
    the effort as its `reasoning` field; its reasoning comes back as `reasoning` and is kept
    as `reasoning_content` like llama-server's."""

    def __init__(self, endpoint, model, sampling=None, timeout=1800, tries=8, backend="llama", api_key=None):
        if backend not in ("llama", "openrouter"):
            raise ValueError(f"backend must be llama or openrouter, got {backend!r}")
        endpoint = endpoint or (OPENROUTER_URL if backend == "openrouter" else None)
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.model, self.sampling, self.timeout, self.tries = model, dict(sampling or {}), timeout, tries
        self.backend, self.endpoint = backend, endpoint
        self.api_key = api_key if api_key or backend != "openrouter" else openrouter_key()

    def identity(self):
        """What this client talks to, recorded with each episode: a llama-server's
        server_identity(); for OpenRouter its model slug (OpenRouter does not say which
        weights serve it), with `weights` "openrouter:<slug>"."""
        if self.backend == "llama":
            return server_identity(self.endpoint)
        return {"server": "openrouter", "endpoint": self.endpoint, "weights": f"openrouter:{self.model}"}

    def run_settings(self):
        return {"reasoning_effort": REASONING_EFFORT, "sampling": dict(self.sampling), "model_name": self.model,
                "endpoint": self.endpoint}

    def __call__(self, messages, max_tokens, tools=None, on_delta=None, on_retry=None, extra=None):
        """`extra` is more of the request's body (a response format, a thinking budget)."""
        body = {"model": self.model, "messages": messages, "max_tokens": int(max_tokens), **self.sampling,
                **(extra or {})}
        if tools:
            body.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        if self.backend == "llama":
            body["chat_template_kwargs"] = {"reasoning_effort": REASONING_EFFORT}
        else:
            body["reasoning"] = {"effort": REASONING_EFFORT}
        if on_delta is not None:
            body.update(stream=True, stream_options={"include_usage": True})
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        delay = 5.0
        for attempt in range(self.tries):
            if attempt and on_retry is not None:
                on_retry()
            request = urllib.request.Request(self.url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    if on_delta is not None:
                        return read_stream(resp, on_delta)
                    out = json.loads(resp.read())
                    for choice in out.get("choices") or []:
                        message = choice.get("message") or {}
                        if message.get("reasoning") and not message.get("reasoning_content"):
                            message["reasoning_content"] = message["reasoning"]
                    return out
            except urllib.error.HTTPError as err:
                if err.code not in RETRY_STATUSES or attempt == self.tries - 1:
                    raise RuntimeError(f"HTTP {err.code}: {err.read()[:2000]!r}") from err
            except (urllib.error.URLError, ConnectionError, TimeoutError) as err:
                if attempt == self.tries - 1:
                    raise
                print(f"[runner] {err!r}", file=sys.stderr, flush=True)
            wait = delay + random.uniform(0, 2)
            print(f"[runner] retrying the model in {wait:.0f} s (attempt {attempt + 1})", file=sys.stderr, flush=True)
            time.sleep(wait)
            delay = min(2 * delay, 120)


def budget_line(turn, max_turns, context, token_budget):
    """The line the model sees after each call: its use against the limits (ceilings, not targets)."""
    return f"turn {turn} of at most {max_turns} | context {context:,} of at most {token_budget:,} tokens"


def run_episode(harness, chat, directive, goals=None, seed=None, token_budget=65536, max_turns=60,
                max_text_only=3, max_reply_tokens=8192, log=print, stream=False, flush_s=0.25, player=None,
                should_stop=None):
    """One episode, up to its end; the verdict is the caller's (finish_episode). `harness.call(method,
    *args)` is an `agent` session (or a fake), `chat(messages, max_tokens, tools)` an OpenAI chat
    completion. `goals` and `player` go to start_episode as they are. With `stream`, the reply's
    pieces go to the harness's live() every `flush_s`. `should_stop()`, when given, is checked
    between turns and while a reply streams; true ends the episode as "aborted" (whoever sets
    it also interrupts a running call). Returns the episode's record, its `ended` the harness's
    ENDED (api.py) and its `messages` the whole chat, for the judge."""
    pending, flushed = [], [time.monotonic()]

    def stopping():
        return should_stop is not None and should_stop()

    def flush():
        if pending:
            harness.call("live", list(pending))
            pending.clear()
        flushed[0] = time.monotonic()

    def on_delta(style, text):
        if stopping():
            raise Aborted
        if pending and pending[-1].get("style") == style:
            pending[-1]["text"] += text
        else:
            pending.append({"kind": "delta", "style": style, "text": text})
        if time.monotonic() - flushed[0] >= flush_s:
            flush()

    def on_retry():
        pending.append({"kind": "restart"})
        flush()

    identity = chat.identity() if hasattr(chat, "identity") else None
    player = {**(player or {}),
              **({"identity": identity, "weights": identity["weights"]} if identity else {}),
              "run": {**(chat.run_settings() if hasattr(chat, "run_settings") else {}),
                      "token_budget": int(token_budget), "max_turns": int(max_turns),
                      "max_text_only": int(max_text_only), "max_reply_tokens": int(max_reply_tokens)}}

    def same_weights():
        if identity is None or identity.get("server") != "llama.cpp":
            return
        now = chat.identity()
        if now["weights"] != identity["weights"] or now.get("gguf_sha256") != identity.get("gguf_sha256"):
            harness.call("log_message", "player", json.dumps({"weights_changed": {"from": identity, "to": now}}))
            raise RuntimeError(f"the model's weights changed mid-episode: {identity['weights']} -> {now['weights']}")

    obs = harness.call("start_episode", directive, goals, seed, None, player)
    tools = obs["tools"]
    messages = [{"role": "system", "content": obs["system"]},
                {"role": "user", "content": [{"type": "text", "text": obs["text"]},
                                             *image_parts(obs.get("images"))]}]
    rec = {"messages": messages, "seed": seed, "episode_index": obs.get("episode_index"), "weights": player.get("weights"),
           "end": None, "success_claimed": None, "verdict": None, "calls": 0, "turns": [],
           "text_only": 0, "context_tokens": 0, "completion_tokens": 0}
    t_start = time.monotonic()
    text_only = 0
    ended = None
    try:
        for turn in range(max_turns):
            if stopping():
                raise Aborted
            same_weights()
            room = token_budget - rec["context_tokens"]
            if room <= 256:
                rec["end"] = "token_budget"
                break
            t0 = time.monotonic()
            if stream:
                pending.append({"kind": "turn"})
                flush()
                response = chat(messages, min(max_reply_tokens, room), tools, on_delta=on_delta, on_retry=on_retry)
                flush()
            else:
                response = chat(messages, min(max_reply_tokens, room), tools)
            gen_s = time.monotonic() - t0
            choice = response["choices"][0]
            msg = choice["message"]
            usage = response.get("usage") or {}
            timings = response.get("timings") or {}
            rec["context_tokens"] = int(usage.get("total_tokens") or 0)
            rec["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or None
            calls = [c for c in (msg.get("tool_calls") or []) if c.get("function", {}).get("name") == "execute_code"]
            info = {"turn": turn, "gen_s": round(gen_s, 2), "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"), "finish": choice.get("finish_reason"),
                    "prompt_tok_s": timings.get("prompt_per_second"), "gen_tok_s": timings.get("predicted_per_second"),
                    "called": bool(calls)}
            harness.call("log_message", "assistant", pieces(content), pieces(reasoning))
            assistant = {"role": "assistant", "content": content}
            if reasoning:
                assistant["reasoning_content"] = reasoning
            if not calls:
                messages.append(assistant)
                rec["turns"].append(info)
                if choice.get("finish_reason") == "length":
                    rec["end"] = "token_budget"
                    break
                text_only += 1
                rec["text_only"] += 1
                if text_only >= max_text_only:
                    rec["end"] = "text_only_limit"
                    break
                harness.call("log_message", "user", NUDGE)
                messages.append({"role": "user", "content": NUDGE})
                continue
            text_only = 0
            call = calls[0]
            call_id = call.get("id") or f"call_{turn}"
            try:
                parsed = json.loads(call["function"].get("arguments") or "{}")
                code, intent = parsed.get("code", ""), parsed.get("intent") or ""
            except (json.JSONDecodeError, AttributeError):
                code, intent = None, ""
            assistant["tool_calls"] = [{"id": call_id, "type": "function",
                                        "function": {"name": "execute_code",
                                                     "arguments": call["function"].get("arguments") or "{}"}}]
            messages.append(assistant)
            if not isinstance(code, str):
                text = "Error:\nexecute_code takes JSON arguments {\"intent\": \"<Check:, State:, Goal:, Motion: lines>\", \"code\": \"<python source>\"}"
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
                harness.call("log_message", "tool", text)
                rec["turns"].append(info)
                continue
            t1 = time.monotonic()
            budget = budget_line(turn + 1, max_turns, rec["context_tokens"], token_budget)
            result = harness.call("execute_code", code if len(code) <= 3000 else pieces(code), budget,
                                  intent if isinstance(intent, str) else str(intent))
            rec["calls"] += 1
            info.update(exec_s=round(time.monotonic() - t1, 2), error=bool(result.get("error")),
                        shown=len(result.get("images") or []))
            rec["turns"].append(info)
            log(f"  turn {turn}: {info['completion_tokens']} tok in {gen_s:.1f} s, exec {info['exec_s']} s"
                f"{', error' if result.get('error') else ''}, context {rec['context_tokens']}")
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result_text(result)})
            if result.get("done"):
                ended = result.get("ended") or {}
                rec["end"] = "done_success" if result.get("success") else "done_failure"
                rec["success_claimed"] = bool(result.get("success"))
                rec["summary"] = result.get("summary")
                break
            if result.get("images"):
                messages.append({"role": "user", "content": image_parts(result["images"])})
            if stopping():
                raise Aborted
        else:
            rec["end"] = "turn_limit"
    except Aborted:
        rec["end"] = "aborted"
    except Exception as err:  # noqa: BLE001 - the episode is saved and the run goes on
        rec["end"] = "aborted" if stopping() else "error"
        if rec["end"] == "error":
            rec["error"] = repr(err)[:2000]
    if ended is None:
        try:
            ended = harness.call("end_episode", None, rec["end"]) or {}
        except Exception as err:  # noqa: BLE001
            rec["end_error"] = repr(err)[:500]
            ended = {}
    rec["ended"] = ended
    rec["robot_verdict"] = ended.get("robot_verdict")
    rec["frames"] = ended.get("frames")
    rec["wall_s"] = round(time.monotonic() - t_start, 1)
    return rec


def judge_ended(chat, rec, log=print):
    """The judge's output on an episode run_episode has just ended, or None when it could not
    judge it (the episode is still worth saving; the reason goes to `log` and rec["judge_error"])."""
    from .judge import judge_episode

    try:
        judgement = judge_episode(chat, rec["messages"], (rec.get("ended") or {}).get("views") or [], rec["success_claimed"])
    except Exception as err:  # noqa: BLE001 - a missing judgement must not lose the episode
        rec["judge_error"] = repr(err)[:500]
        log(f"the judge failed: {rec['judge_error']}")
        return None
    return judgement


def judgement_text(judgement):
    """A judgement as a person reads it."""
    lines = [f"judge: {judgement['verdict']}. {judgement['why']}"]
    return "\n".join(lines + [f"  call {f['call']}: {f['feedback']}" for f in judgement["feedback"]])


class _Harness:
    """The `agent` session, reopened if the link drops (the server keeps the episode)."""

    def __init__(self, address):
        self.address, self.session = address, None

    def call(self, method, *args):
        from thesis.utils.wire import Session

        if self.session is None or not self.session.alive:
            self.session = Session(self.address, "agent", {"client": "runner"}, timeout=1800)
        return self.session.call(method, *args)


def parse_goal(spec, cameras=None):
    """A --goal as start_episode's GOAL: `render:<camera>`, `camera:<camera>` (captured when the
    episode starts) or an image file, each optionally followed by `=<tag>`."""
    source, _, tag = spec.partition("=")
    kind, _, camera = source.partition(":")
    if kind in ("render", "camera") and camera:
        return {"tag": tag or f"goal, seen from {camera}", kind: camera}
    from pathlib import Path

    path = Path(source).expanduser()
    if not path.is_file():
        raise SystemExit(f"--goal {spec!r}: not render:<camera>, camera:<camera> or an image file")
    return {"tag": tag or f"goal image {path.name}", "file": str(path)}


def resolve_goals(harness, goals):
    """GOALs as the harness takes them: `camera` goals captured now, files sent as JPEG."""
    import io

    from PIL import Image

    out = []
    for goal in goals:
        goal = dict(goal)
        if "camera" in goal:
            goal["capture"] = harness.call("capture", goal.pop("camera"))["id"]
        elif "file" in goal:
            with Image.open(goal.pop("file")) as img:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=95)
            goal["jpeg"] = buf.getvalue()
        out.append(goal)
    return out


def ask_verdict(index):
    """Success / fail / skip / discard at the terminal: True, False, None, or "discard"."""
    while True:
        answer = input(f"episode {index}: did the scene reach the goal? [y]es / [n]o / [s]kip / [d]iscard ").strip().lower()
        if answer in ("y", "yes", "n", "no", "s", "skip", "d", "discard"):
            return {"y": True, "n": False, "s": None, "d": "discard"}[answer[0]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--harness", default="localhost:8765")
    p.add_argument("--repo-id", help="the dataset the harness records into (in its LeRobot cache); "
                                     "required unless it records nothing")
    p.add_argument("--backend", choices=("llama", "openrouter"), default="llama")
    p.add_argument("--endpoint", default=None, help="the model's OpenAI-compatible base URL "
                                                    "(default: http://127.0.0.1:8093/v1, or OpenRouter's)")
    p.add_argument("--model", default="qwen4")
    count = p.add_mutually_exclusive_group()
    count.add_argument("--episodes", type=int, default=1, help="episodes to run (default 1)")
    count.add_argument("--seeds", type=int, nargs="+",
                       help="one episode per seed, the scene redrawn from it (robots with privileged.reseed)")
    p.add_argument("--directive", required=True, help="the task in words, and what the goals show")
    p.add_argument("--goal", action="append", default=[],
                   help="a goal image, repeatable, in order: render:<camera>, camera:<camera> (captured at "
                        "each start) or a file, each optionally =<tag>")
    p.add_argument("--token-budget", type=int, default=65536, help="context tokens per episode")
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--max-text-only", type=int, default=3)
    p.add_argument("--max-reply-tokens", type=int, default=8192)
    p.add_argument("--sampling", default='{"temperature": 0.6, "top_p": 0.95, "top_k": 20}')
    p.add_argument("--no-judge", action="store_true", help="don't have the model judge each episode (judge.py)")
    p.add_argument("--no-ask", action="store_true",
                   help="autonomous practice: never wait for a person. Episodes are saved with the judge's output and "
                        "no human verdict, and the next starts by itself, on the scene as the last one left it")
    p.add_argument("--stream", action="store_true", help="stream replies and pass them to the harness's live()")
    a = p.parse_args(argv)
    if a.episodes < 1:
        p.error("--episodes must be at least 1")
    harness = _Harness(a.harness)
    about = harness.call("describe")
    if a.repo_id:
        harness.call("open_dataset", a.repo_id)
    elif about.get("record") and not about.get("repo_id"):
        p.error("the harness records episodes: name the dataset with --repo-id")
    endpoint = a.endpoint or ("http://127.0.0.1:8093/v1" if a.backend == "llama" else None)
    chat = ChatClient(endpoint, a.model, json.loads(a.sampling), backend=a.backend)
    goals = [parse_goal(g) for g in a.goal]
    self_resetting = "privileged.reset_scene" in (about.get("provides") or [])
    seeds = a.seeds or [None] * a.episodes
    for i, seed in enumerate(seeds):
        name = f"episode {i + 1}/{len(seeds)}" + ("" if seed is None else f" (seed {seed})")
        if i and not self_resetting and not a.no_ask:
            input(f"reset the scene, then press ENTER for {name} ")
        print(name, flush=True)
        rec = run_episode(harness, chat, a.directive, resolve_goals(harness, goals), seed=seed,
                          token_budget=a.token_budget, max_turns=a.max_turns,
                          max_text_only=a.max_text_only, max_reply_tokens=a.max_reply_tokens,
                          log=lambda s: print(s, flush=True), stream=a.stream,
                          player={"backend": a.backend, "model": a.model})
        verdict = rec["robot_verdict"]
        judging = None
        if rec["ended"].get("pending") and not a.no_judge and rec["end"] != "error":
            judging = ThreadPoolExecutor(1).submit(judge_ended, chat, rec, lambda s: print(s, flush=True))
        if verdict is None and about.get("judge") and rec["ended"].get("pending") and not a.no_ask:
            verdict = ask_verdict(rec.get("episode_index"))
        if verdict == "discard":
            harness.call("discard_episode")
            saved = {"episode_index": None}
        else:
            judgement = judging.result() if judging else None
            if judgement:
                print(judgement_text(judgement), flush=True)
            saved = harness.call("finish_episode", verdict, pieces(json.dumps(judgement)) if judgement else None)
        print(f"{name}: {rec['end']} verdict={verdict} saved_as={saved.get('episode_index')} calls={rec['calls']} "
              f"context={rec['context_tokens']} wall={rec['wall_s']} s", flush=True)
        if a.no_ask and rec["end"] == "error":
            raise SystemExit(f"stopping: the episode ended on an error: {rec.get('error')}")


if __name__ == "__main__":
    main()
