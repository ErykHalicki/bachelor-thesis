"""An MCP server (stdio) that lets Claude Code drive the robot agent harness.

Claude Code talks MCP to this process over stdin/stdout; this process opens one session of
kind `agent` on the harness server (`thesis.utils.wire.Session`) and forwards each tool to
the session method of the same name (`thesis.experiments.agent.api` is the contract).

Setup:
    1. Start the harness server on the robot or sim box, e.g. on eryk-pc:
           python main.py run=agent_real    (or run=agent_genesis)
    2. Install the MCP SDK into this repo's venv (the `agent` extra, `mcp>=1.2,<2`: 2.x
       renamed FastMCP to MCPServer and dropped `mcp.server.fastmcp`).
    3. Register with Claude Code:
           claude mcp add robot-harness -- <repo>/.venv/bin/python -m thesis.scripts.agent_mcp --server eryk-pc:8765 \
               --player-model <the Claude model id>
       The address can also come from env `AGENT_HARNESS` (default localhost:8765).
       Images reach Claude as the harness's own JPEG bytes, unchanged.

Tools: start_episode, execute_code, end_episode, finish_episode, discard_episode, stop,
status. Harness errors come back as MCP tool errors (isError) carrying the server's message.
stdout is the MCP channel, so everything this process logs goes to stderr.

With --execute-only it serves execute_code alone: the evaluation GUI starts and ends the
episode itself and runs a headless Claude Code as the player (experiments/agent/claude_code.py).
--max-turns M then adds "turn N of at most M" to each call's status line.
"""

import argparse
import io
import logging
import os
import sys

from typing import Annotated

import anyio
from pydantic import Field
from lerobot.transport.protocol import ProtocolError
from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError
from PIL import Image as PILImage

from thesis.experiments.agent.api import EXECUTE_CODE_SCHEMA, INTENT_DOC
from thesis.utils.wire import Session

log = logging.getLogger("agent_mcp")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--server", default=os.environ.get("AGENT_HARNESS", "localhost:8765"),
                    help="harness address host:port (default: env AGENT_HARNESS or localhost:8765)")
parser.add_argument("--execute-only", action="store_true", help="serve execute_code alone (the GUI holds the episode)")
parser.add_argument("--player-model", default=os.environ.get("AGENT_PLAYER_MODEL"),
                    help="the Claude model id driving the episode (env AGENT_PLAYER_MODEL), recorded as the "
                         "episode's player weights; required for start_episode")
parser.add_argument("--max-turns", type=int, default=None, help="with --execute-only: the turn limit shown each call")
args, _ = parser.parse_known_args()

mcp = FastMCP("robot-harness")
_session: Session | None = None
_turns = 0


def _open() -> Session:
    global _session
    if _session is None or not _session.alive:
        log.info("opening agent session on %s", args.server)
        _session = Session(args.server, "agent", {"client": "claude-code"},
                           timeout=900)
    return _session


IDEMPOTENT = {"status", "stop"}


def _call(method, *call_args):
    """One session call. A dropped link reopens the session on the next call (the server
    keeps the episode across reconnects); only idempotent calls are retried at once, since
    re-sending execute_code could run a motion twice. Server-side errors become MCP tool errors."""
    global _session
    try:
        for attempt in (0, 1):
            try:
                return _open().call(method, *call_args)
            except ConnectionError as err:
                log.warning("%s: %s (attempt %d)", method, err, attempt + 1)
                if _session is not None:
                    _session._drop()
                _session = None
                if attempt or method not in IDEMPOTENT:
                    raise ToolError(f"link to the harness at {args.server} dropped during {method}: {err}. "
                                    "It may or may not have run; call status() before retrying.") from err
    except ProtocolError as err:
        raise ToolError(str(err)) from err
    except TimeoutError as err:
        _session = None
        raise ToolError(f"{method} timed out after 900 s; the link was dropped: {err}") from err


async def _run(method, *call_args):
    return await anyio.to_thread.run_sync(lambda: _call(method, *call_args))


def _jpeg(data) -> Image:
    """The harness's JPEG bytes, passed on unchanged: Claude gets exactly what was recorded."""
    return Image(data=bytes(data), format="jpeg")


def _images(items):
    content = []
    for item in items or []:
        content += [f"[{item['label']}]", _jpeg(item["jpeg"])]
    return content


def _goal(spec):
    """A goal as start_episode takes it: render:<camera>, or an image file sent as JPEG."""
    path, _, tag = spec.partition("=")
    if path.startswith("render:"):
        return {"tag": tag or f"goal, rendered from {path[7:]}", "render": path[7:]}
    with PILImage.open(os.path.expanduser(path)) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=95)
    return {"tag": tag or f"goal image {os.path.basename(path)}", "jpeg": buf.getvalue()}


async def start_episode(directive: str, goals: list[str] | None = None,
                        hardware_notes: str | None = None):
    """Reset the scene and start a recorded episode. `directive` is the task in words (with
    goal images, what they show and what to do with them). `goals` are goal images in order,
    each an image file or "render:<camera>" for a sim's own render, optionally followed by
    "=<tag>" naming what it shows. `hardware_notes` (words) replace the embodiment's
    description of the rig (where the cameras sit, what the arm can't do), for this episode. Returns the harness's
    instructions (the system prompt it records), then the first message: its text and
    images (the goals, then one per camera)."""
    if not args.player_model:
        raise ToolError("the MCP server was started without --player-model (or AGENT_PLAYER_MODEL): every "
                        "recorded episode names the model that played it")
    obs = await _run("start_episode", directive, [_goal(g) for g in goals or []], None, hardware_notes,
                     {"backend": "claude-code-mcp", "model": args.player_model,
                      "weights": f"claude:{args.player_model}"})
    return [obs["system"], obs["text"], *_images(obs.get("images"))]


async def execute_code(intent: Annotated[str, Field(description=INTENT_DOC)],
                       code: Annotated[str, Field(description="Python source to run.")]):
    global _turns
    _turns += 1
    budget = f"turn {_turns} of at most {args.max_turns}" if args.max_turns else None
    result = await _run("execute_code", code, budget, intent or "")
    content = []
    if result.get("output"):
        content.append(result["output"])
    if result.get("error"):
        content.append(f"Error:\n{result['error']}")
    content.append(result["status"])
    if result.get("done"):
        content.append(f"Episode ended: done=True success={result.get('success')} "
                       f"summary={result.get('summary')!r}")
    return content + _images(result.get("images"))


async def end_episode(success: bool | None = None, summary: str | None = None):
    """End the current episode without done() (an abort). It then waits for its verdict:
    finish_episode or discard_episode. A no-op with no episode active."""
    ended = await _run("end_episode", success, summary)
    return f"episode ended, waiting for its verdict: {ended.get('frames')} frames" if ended.get("pending") else "no episode active"


async def finish_episode(verdict: bool | None = None):
    """Save the ended episode with its verdict: true (reached the goal), false, or null (none)."""
    return str(await _run("finish_episode", verdict))


async def discard_episode():
    """Drop the ended episode: nothing of it is saved."""
    return str(await _run("discard_episode"))


async def stop():
    """Halt motion now: queued waypoints are dropped and the arm holds where it is."""
    return str(await _run("stop"))


async def status():
    """One line: gripper and end effector pose."""
    return str(await _run("status"))


mcp.tool(description=EXECUTE_CODE_SCHEMA["function"]["description"])(execute_code)
if not args.execute_only:
    for _tool in (start_episode, end_episode, finish_episode, discard_episode, stop, status):
        mcp.tool()(_tool)


def main():
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    log.info("serving MCP on stdio for harness %s", args.server)
    mcp.run("stdio")


if __name__ == "__main__":
    main()
