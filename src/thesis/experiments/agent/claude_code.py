"""Claude Code as the player: a headless `claude -p` whose only tool is execute_code, served
by `thesis.scripts.agent_mcp --execute-only` against the same harness (its `agent` session). For quick checks of
the harness and the prompt with a strong model; the GUI's "claude" backend.

The GUI starts the episode itself (start_episode on its own link), then hands Claude the
harness's system prompt (in place of Claude Code's own, with no built-in tools, no MCP but
the robot's, and no settings or memory files: it runs in an empty directory with
--setting-sources local) and the first message, images included, as stream-json. Claude's
text and thinking are recorded with log_message as each block finishes, which is before the
tool call it leads to is even streamed. A reply with no tool call while the episode is still
running gets the runner's nudge, up to `max_text_only` in a row. Returns a record shaped like
run_episode's.
"""

import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .runner import NUDGE, image_parts

STYLES = {"text_delta": "content", "thinking_delta": "reasoning", "input_json_delta": "code"}


def first_message(obs):
    """The harness's first message as an Anthropic user turn: text, then label + JPEG per image."""
    content = [{"type": "text", "text": obs["text"]}]
    for part in image_parts(obs.get("images")):
        if part["type"] == "text":
            content.append(part)
        else:
            data = part["image_url"]["url"].split(",", 1)[1]
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    return {"type": "user", "message": {"role": "user", "content": content}}


def command(model, max_turns, mcp_config, system_prompt_file):
    return ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--include-partial-messages", "--model", model, "--max-turns", str(max_turns),
            "--tools", "", "--strict-mcp-config", "--mcp-config", str(mcp_config),
            "--allowedTools", "mcp__robot__execute_code", "--setting-sources", "local",
            "--no-session-persistence", "--system-prompt-file", str(system_prompt_file)]


def run_claude_episode(episode, harness, address, directive, goals=None, model="sonnet", max_turns=60,
                       max_text_only=3, player=None, should_stop=None, seed=None):
    """One episode with Claude Code playing. `episode` is the GUI's `agent` link: it starts the
    episode and is then closed, freeing the kind for the MCP server Claude starts (at
    `address`, host:port). `harness` is the GUI's `control` link, which logs Claude's turns
    and ends the episode."""
    t0 = time.monotonic()
    rec = {"seed": seed, "episode_index": None, "end": None, "success_claimed": None, "verdict": None,
           "calls": 0, "turns": [], "context_tokens": 0, "wall_s": None}
    obs = episode.call("start_episode", directive, goals, seed, None, player)
    episode.close()
    rec["episode_index"] = obs.get("episode_index")
    work = Path(tempfile.mkdtemp(prefix="agent_claude_"))
    (work / "system.txt").write_text(obs["system"])
    (work / "mcp.json").write_text(json.dumps({"mcpServers": {"robot": {
        "command": sys.executable,
        "args": ["-m", "thesis.scripts.agent_mcp", "--server", address, "--execute-only", "--max-turns", str(max_turns)],
    }}}))
    proc: subprocess.Popen[str] = subprocess.Popen(command(model, max_turns, work / "mcp.json", work / "system.txt"), cwd=work,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    stdin, stdout, errors = proc.stdin, proc.stdout, proc.stderr
    assert stdin is not None and stdout is not None and errors is not None
    stderr = []
    threading.Thread(target=lambda: stderr.extend(errors), daemon=True).start()

    def send(message):
        stdin.write(json.dumps(message) + "\n")
        stdin.flush()

    def watch_stop():
        while proc.poll() is None:
            if should_stop is not None and should_stop():
                proc.terminate()
                return
            time.sleep(0.2)

    threading.Thread(target=watch_stop, daemon=True).start()
    send(first_message(obs))
    text_only, called = 0, False
    try:
        for line in stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "stream_event":
                inner = event.get("event") or {}
                live = None
                if inner.get("type") == "message_start":
                    live = {"kind": "turn"}
                elif inner.get("type") == "content_block_delta":
                    delta = inner.get("delta") or {}
                    text = delta.get("text") or delta.get("thinking") or delta.get("partial_json")
                    style = STYLES.get(str(delta.get("type")))
                    if text and style:
                        live = {"kind": "delta", "style": style, "text": text}
                if live is not None:
                    try:
                        harness.call("live", [live])
                    except Exception:  # noqa: BLE001 - the live view only
                        pass
            elif kind == "assistant":
                content = (event.get("message") or {}).get("content") or []
                text = "".join(c.get("text", "") for c in content if c.get("type") == "text")
                thinking = "".join(c.get("thinking", "") for c in content if c.get("type") == "thinking")
                if text or thinking:
                    harness.call("log_message", "assistant", text or None, thinking or None)
                if any(c.get("type") == "tool_use" for c in content):
                    called = True
                    rec["calls"] += 1
                    text_only = 0
                usage = (event.get("message") or {}).get("usage") or {}
                rec["context_tokens"] = max(rec["context_tokens"], sum(
                    int(usage.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                     "cache_creation_input_tokens", "output_tokens")))
            elif kind == "result":
                about = harness.call("describe")
                if not about.get("episode_active"):
                    rec["end"] = "done"
                    break
                if event.get("subtype") == "error_max_turns" or rec["calls"] >= max_turns:
                    rec["end"] = "turn_limit"
                    break
                text_only = 0 if called else text_only + 1
                called = False
                if text_only >= max_text_only:
                    rec["end"] = "text_only"
                    break
                harness.call("log_message", "user", NUDGE)
                send({"type": "user", "message": {"role": "user", "content": NUDGE}})
        else:
            rec["end"] = "aborted" if should_stop is not None and should_stop() else "error"
            if rec["end"] == "error":
                rec["error"] = "claude exited: " + "".join(stderr)[-1500:]
    finally:
        try:
            stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    about = harness.call("describe")
    if about.get("episode_active"):
        ended = harness.call("end_episode", None, rec["end"])
    else:
        ended = {"pending": about.get("pending"), "robot_verdict": about.get("robot_verdict"),
                 "frames": about.get("pending_frames")}
    rec["ended"] = ended or {}
    rec["robot_verdict"] = rec["ended"].get("robot_verdict")
    rec["frames"] = rec["ended"].get("frames")
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    return rec
