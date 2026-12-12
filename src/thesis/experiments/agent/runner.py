"""The agent runner: a model behind an OpenAI-compatible endpoint (llama-server) plays
episodes on the harness server, through the same `agent` session the MCP client and the
REPL use (api.py is the contract).

    python -m thesis.experiments.agent.runner --harness localhost:8765 \
        --endpoint http://127.0.0.1:8093/v1 --model qwen4 --seeds 0 1 2 --out rollouts.jsonl

Per episode: start_episode(seed) with the sim's own task and goal render, then per model turn
log_message("assistant", content, reasoning) and, if the turn called the tool, execute_code.
The turn rules (docs/agent-rl-plan.md, Agent):
  - a call that does not run done(): its result goes back (a tool message, then the show()n
    views as a user message) and the model continues;
  - a text-only reply: the nudge goes back as a user message; `max_text_only` in a row end
    the episode as a failure;
  - done(): ends the episode;
  - the context is append-only, reasoning included (sent back as `reasoning_content`, which
    llama.cpp's template keeps), and an episode whose context reaches `token_budget` ends
    as a timeout.
The request shape (native tool calling, one tool, parallel calls off, sampling overrides,
retries on 429/5xx) follows DeformGuava's NativeTools / OpenAICompatProvider.

With `--stream` the reply is requested as a stream and its pieces (reasoning, text, the code
as it is written) are passed to the harness's `live()` a few times a second, for a watcher
(debug/agent_live.py); the reply the model gets back and the transcript are the same.

Each episode's outcome goes to `--out` as one JSON line: how it ended, the sim's privileged
verdict, calls, tokens, robot seconds and wall-clock per turn.
"""

import argparse
import base64
import io
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np

from .api import EXECUTE_CODE_SCHEMA, SYSTEM_PROMPT

NUDGE = "The task isn't marked complete. Call `done()` when finished, otherwise continue."
RETRY_STATUSES = {429, 500, 502, 503, 504}


def jpeg_url(image, quality=90):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def image_parts(items, quality=90):
    parts = []
    for item in items or []:
        parts += [{"type": "text", "text": f"[{item['label']}]"},
                  {"type": "image_url", "image_url": {"url": jpeg_url(item["image"], quality)}}]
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
    `on_delta(style, text)` called for each piece of reasoning, text and code."""
    content, reasoning, calls, finish, usage, timings = [], [], {}, None, None, None
    sent_code = 0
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
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
                on_delta("reasoning", delta["reasoning_content"])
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


class ChatClient:
    """POST /chat/completions with the one tool, retrying transient HTTP errors. With
    `on_delta` the reply is streamed and its pieces passed on as they come."""

    def __init__(self, endpoint, model, sampling=None, timeout=1800, tries=8):
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.model, self.sampling, self.timeout, self.tries = model, dict(sampling or {}), timeout, tries

    def __call__(self, messages, max_tokens, on_delta=None, on_retry=None):
        body = {"model": self.model, "messages": messages, "tools": [EXECUTE_CODE_SCHEMA], "tool_choice": "auto",
                "parallel_tool_calls": False, "max_tokens": int(max_tokens), **self.sampling}
        if on_delta is not None:
            body.update(stream=True, stream_options={"include_usage": True})
        data = json.dumps(body).encode()
        delay = 5.0
        for attempt in range(self.tries):
            if attempt and on_retry is not None:
                on_retry()
            request = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    return json.loads(resp.read()) if on_delta is None else read_stream(resp, on_delta)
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


def run_episode(harness, chat, seed=None, task=None, token_budget=32768, max_turns=60, max_text_only=3,
                max_reply_tokens=8192, jpeg_quality=90, log=print, stream=False, flush_s=0.25):
    """One episode. `harness.call(method, *args)` is an `agent` session (or a fake), `chat(messages,
    max_tokens)` an OpenAI chat completion. With `stream`, the reply's pieces go to the
    harness's live() every `flush_s`. Returns the episode's record."""
    pending, flushed = [], [time.monotonic()]

    def flush():
        if pending:
            harness.call("live", list(pending))
            pending.clear()
        flushed[0] = time.monotonic()

    def on_delta(style, text):
        if pending and pending[-1].get("style") == style:
            pending[-1]["text"] += text
        else:
            pending.append({"kind": "delta", "style": style, "text": text})
        if time.monotonic() - flushed[0] >= flush_s:
            flush()

    def on_retry():
        pending.append({"kind": "restart"})
        flush()

    obs = harness.call("start_episode", task, None, seed)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": obs["text"]},
                                             *image_parts(obs.get("images"), jpeg_quality)]}]
    rec = {"seed": seed, "episode_index": obs.get("episode_index"), "task": obs["text"].splitlines()[0],
           "end": None, "success_claimed": None, "task_success": None, "calls": 0, "turns": [],
           "text_only": 0, "context_tokens": 0, "completion_tokens": 0}
    t_start = time.monotonic()
    text_only = 0
    ended = None
    try:
        for turn in range(max_turns):
            room = token_budget - rec["context_tokens"]
            if room <= 256:
                rec["end"] = "token_budget"
                break
            t0 = time.monotonic()
            if stream:
                pending.append({"kind": "turn"})
                flush()
                response = chat(messages, min(max_reply_tokens, room), on_delta=on_delta, on_retry=on_retry)
                flush()
            else:
                response = chat(messages, min(max_reply_tokens, room))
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
                code = json.loads(call["function"].get("arguments") or "{}").get("code", "")
            except (json.JSONDecodeError, AttributeError):
                code = None
            assistant["tool_calls"] = [{"id": call_id, "type": "function",
                                        "function": {"name": "execute_code",
                                                     "arguments": call["function"].get("arguments") or "{}"}}]
            messages.append(assistant)
            if not isinstance(code, str):
                text = "Error:\nexecute_code takes JSON arguments {\"code\": \"<python source>\"}"
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
                harness.call("log_message", "tool", text)
                rec["turns"].append(info)
                continue
            t1 = time.monotonic()
            result = harness.call("execute_code", code if len(code) <= 3000 else pieces(code))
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
                messages.append({"role": "user", "content": image_parts(result["images"], jpeg_quality)})
        else:
            rec["end"] = "turn_limit"
    except Exception as err:  # noqa: BLE001 - the episode is saved and the run goes on
        rec["end"] = "error"
        rec["error"] = repr(err)[:2000]
    if ended is None:
        try:
            ended = harness.call("end_episode", False if rec["end"] != "error" else None, rec["end"]) or {}
        except Exception as err:  # noqa: BLE001
            rec["end_error"] = repr(err)[:500]
            ended = {}
    rec["task_success"] = ended.get("task_success")
    rec["report"] = ended.get("report")
    rec["frames"] = ended.get("frames")
    rec["wall_s"] = round(time.monotonic() - t_start, 1)
    return rec


class _Harness:
    """The `agent` session, reopened if the link drops (the server keeps the episode)."""

    def __init__(self, address):
        self.address, self.session = address, None

    def call(self, method, *args):
        from thesis.utils.wire import Session

        if self.session is None or not self.session.alive:
            self.session = Session(self.address, "agent", {"client": "runner", "jpeg_quality": 90}, timeout=1800)
        return self.session.call(method, *args)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--harness", default="localhost:8765")
    p.add_argument("--endpoint", default="http://127.0.0.1:8093/v1")
    p.add_argument("--model", default="qwen4")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--task", default=None, help="instruction; default the sim's own")
    p.add_argument("--token-budget", type=int, default=32768, help="context tokens per episode")
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--max-text-only", type=int, default=3)
    p.add_argument("--max-reply-tokens", type=int, default=8192)
    p.add_argument("--sampling", default='{"temperature": 0.6, "top_p": 0.95, "top_k": 20}')
    p.add_argument("--out", required=True, help="append one JSON line per episode")
    p.add_argument("--stream", action="store_true", help="stream replies and pass them to the harness's live()")
    a = p.parse_args(argv)
    harness = _Harness(a.harness)
    chat = ChatClient(a.endpoint, a.model, json.loads(a.sampling))
    for seed in a.seeds:
        print(f"episode seed {seed}", flush=True)
        rec = run_episode(harness, chat, seed=seed, task=a.task, token_budget=a.token_budget, max_turns=a.max_turns,
                          max_text_only=a.max_text_only, max_reply_tokens=a.max_reply_tokens,
                          log=lambda s: print(s, flush=True), stream=a.stream)
        print(f"seed {seed}: {rec['end']} task_success={rec['task_success']} calls={rec['calls']} "
              f"context={rec['context_tokens']} wall={rec['wall_s']} s", flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
