"""An MCP server (stdio) that lets Claude Code drive the robot agent harness.

Claude Code talks MCP to this process over stdin/stdout; this process opens one session of
kind `agent` on the harness server (`thesis.utils.wire.Session`) and forwards each tool to
the session method of the same name (`thesis.experiments.agent.api` is the contract).

Setup:
    1. Start the harness server on the robot or sim box, e.g. on eryk-pc:
           python main.py run=agent_genesis
    2. Install the MCP SDK into this repo's venv (the `agent` extra, `mcp>=1.2,<2`: 2.x
       renamed FastMCP to MCPServer and dropped `mcp.server.fastmcp`).
    3. Register with Claude Code:
           claude mcp add robot-harness -- <repo>/.venv/bin/python -m thesis.scripts.agent_mcp --server eryk-pc:8765
       The address can also come from env `AGENT_HARNESS` (default localhost:8765).
       `--max-side` (default 768) caps the longest side of every image sent to Claude.

Tools: start_episode, execute_code, end_episode, stop, status. Harness errors come back as
MCP tool errors (isError) carrying the server's message. stdout is the MCP channel, so
everything this process logs goes to stderr.
"""

import argparse
import io
import logging
import os
import sys

import anyio
import numpy as np
from lerobot.transport.protocol import ProtocolError
from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError
from PIL import Image as PILImage

from thesis.experiments.agent.api import EXECUTE_CODE_SCHEMA
from thesis.utils.wire import Session

log = logging.getLogger("agent_mcp")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--server", default=os.environ.get("AGENT_HARNESS", "localhost:8765"),
                    help="harness address host:port (default: env AGENT_HARNESS or localhost:8765)")
parser.add_argument("--max-side", type=int, default=768, help="longest image side sent to Claude, pixels")
parser.add_argument("--jpeg-quality", type=int, default=85)
args, _ = parser.parse_known_args()

mcp = FastMCP("robot-harness")
_session: Session | None = None


def _open() -> Session:
    global _session
    if _session is None or not _session.alive:
        log.info("opening agent session on %s", args.server)
        _session = Session(args.server, "agent", {"client": "claude-code", "jpeg_quality": args.jpeg_quality},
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


def _jpeg(frame) -> Image:
    img = PILImage.fromarray(np.asarray(frame, dtype=np.uint8))
    if max(img.size) > args.max_side:
        img.thumbnail((args.max_side, args.max_side), PILImage.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=args.jpeg_quality)
    return Image(data=buf.getvalue(), format="jpeg")


def _images(items):
    content = []
    for item in items or []:
        content += [f"[{item['label']}]", _jpeg(item["image"])]
    return content


@mcp.tool()
async def start_episode(task: str, goal_image_path: str | None = None):
    """Reset the scene and start a recorded episode for `task`. Optionally give a goal image
    file; with none, a sim renders its own goal. Returns the observation text and images
    (goal first, then one per camera)."""
    goal = None
    if goal_image_path:
        with PILImage.open(os.path.expanduser(goal_image_path)) as img:
            goal = np.asarray(img.convert("RGB"), dtype=np.uint8)
    obs = await _run("start_episode", task, goal)
    return [obs["text"], *_images(obs.get("images"))]


@mcp.tool(description=EXECUTE_CODE_SCHEMA["function"]["description"])
async def execute_code(code: str):
    result = await _run("execute_code", code)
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


@mcp.tool()
async def end_episode(success: bool | None = None, summary: str | None = None):
    """Save the current episode without done() (an abort). A no-op with no episode active."""
    saved = await _run("end_episode", success, summary)
    return f"episode saved: {saved}" if saved else "no episode active"


@mcp.tool()
async def stop():
    """Halt motion now: queued waypoints are dropped and the arm holds where it is."""
    return str(await _run("stop"))


@mcp.tool()
async def status():
    """One line: episode, gripper, fingertip pose."""
    return str(await _run("status"))


def main():
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    log.info("serving MCP on stdio for harness %s", args.server)
    mcp.run("stdio")


if __name__ == "__main__":
    main()
