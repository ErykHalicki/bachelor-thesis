"""The agent runner as a local web page: set the servers, the dataset, the model, the
directive and its goal images, run episodes one at a time, judge them, and watch them live.

    ./src/thesis/scripts/agent/run_evaluation_gui.sh          # prints the page's link
    python -m thesis.experiments.agent.gui --port 8800
    python -m thesis.experiments.agent.gui --watch HOST:PORT  # watch only: no controls
    python -m thesis.experiments.agent.gui --ssh pc --out ~/School/thesis/scratch/agent_eval/run --slots 2

Nothing here knows the robot: its cameras, state names and what it provides (a self-check,
rendered goals, being posed by hand) come from the harness's describe(). Episodes are
open-ended: Start runs one (runner.run_episode, or a headless Claude Code for the claude
backend), its end asks for the verdict (Success / Fail / Skip; an abort also offers Discard),
then the scene is reset and Next runs the next with the same directive and goals. A robot
that judges itself gives its own verdict.

The model also judges each episode (judge.py, "the model judges" under the episode's buttons)
while the page asks for the person's verdict; what it says shows once they have given theirs,
and is saved with the episode, apart from the verdict. With "ask me for the verdict" off,
nobody is asked: the episode is saved with only the judge's output and the next one starts by
itself, until Abort, an error, or the switch is turned back on. Both switches are read when an
episode ends.

The page polls this process; this process holds the harness's `agent` session for the
episode (opened when the first one starts), its `control` session for everything that must
answer while a call runs (interrupt, capture, posing, the dataset, verdicts) and its `watch`
session on a thread, whose frames, state and live log it keeps for the page. With the claude
backend the GUI starts the episode over `agent` and then lets it go to the MCP server that
Claude Code starts, logging Claude's turns over `control`. Server addresses, directives, repo ids, models and the
advanced settings are remembered in ~/.config/thesis/agent_gui.json (never an API key), and
the goal images of the last RECENT_GOAL_SETS episodes started in its agent_goals/ folder, so
a set can be picked again after the harness or the GUI restarts.

With --watch or --ssh it only watches: the live view of one harness, or of each slot of an
agent_eval.sbatch job (the job's $OUT/logs/harness_ports on that host, tunnelled over ssh).
"""

import argparse
import base64
import hashlib
import io
import json
import socket
import subprocess
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from thesis.utils import wire
from thesis.utils.stream.server import EXTERNAL

from .gui_page import board_page, page
from .runner import OPENROUTER_URL, ChatClient, judge_ended, openrouter_key, pieces, run_episode

SETTINGS_PATH = Path.home() / ".config" / "thesis" / "agent_gui.json"
RECENT = 25
RECENT_GOAL_SETS = 12
OLD_TOKEN_BUDGET = 32768
ADVANCED = {"token_budget": 65536, "max_turns": 60, "max_text_only": 3, "max_reply_tokens": 8192,
            "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
            "judge": True,   # the model judges each ended episode (judge.py)
            "ask": True}     # a person gives each episode's verdict; False: autonomous practice
DEFAULT_ENDPOINT = {"llama": "http://100.102.68.50:8093/v1", "openrouter": OPENROUTER_URL, "claude": ""}
DEFAULT_MODEL = {"llama": "qwen4", "openrouter": "qwen/qwen3-vl-235b-a22b-instruct", "claude": "sonnet"}
CHART_SECONDS = 30.0
FRAME_QUALITY = 80


def jpeg_bytes(image, quality=FRAME_QUALITY):
    """An image from the wire (an RGB array, or JPEG bytes already) as JPEG bytes."""
    if isinstance(image, bytes | bytearray):
        return bytes(image)
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def data_url(image):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes(image)).decode()


class Settings:
    """What the page remembers between sessions, in SETTINGS_PATH."""

    def __init__(self, path=SETTINGS_PATH):
        self.path, self.lock = Path(path), threading.Lock()
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}
        self.data.setdefault("recent", {})
        stored = self.data.get("advanced") or {}
        if stored.get("token_budget") == OLD_TOKEN_BUDGET:
            stored.pop("token_budget")
        self.data["advanced"] = {**ADVANCED, **stored}
        self.data.setdefault("last", {})
        self.data.setdefault("goal_sets", [])
        self.goal_dir = self.path.parent / "agent_goals"

    def remember_goals(self, directive, goals):
        """Put a started episode's goals first among the saved sets: each goal's tag and source,
        and its JPEG (the exact bytes the model got) in goal_dir, or the camera of a render."""
        if not goals:
            return
        entries = []
        with self.lock:
            self.goal_dir.mkdir(parents=True, exist_ok=True)
            for g in goals:
                entry = {"tag": g["tag"], "source": g["source"]}
                if g.get("data") is not None:
                    name = hashlib.sha256(g["data"]).hexdigest()[:16] + ".jpg"
                    if not (self.goal_dir / name).exists():
                        (self.goal_dir / name).write_bytes(g["data"])
                    entry["file"] = name
                else:
                    entry["render"] = g["render"]
                entries.append(entry)
            key = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()[:12]
            kept = [s for s in self.data["goal_sets"] if s["key"] != key]
            self.data["goal_sets"] = [{"key": key, "saved": time.strftime("%m-%d %H:%M"), "directive": directive,
                                       "goals": entries}, *kept][:RECENT_GOAL_SETS]
            used = {g["file"] for s in self.data["goal_sets"] for g in s["goals"] if "file" in g}
            for f in self.goal_dir.glob("*.jpg"):
                if f.name not in used:
                    f.unlink(missing_ok=True)
            self.save()

    def goal_set(self, key):
        """A saved set's goals as [{tag, source, data (JPEG bytes) or render}]."""
        with self.lock:
            found = next((s for s in self.data["goal_sets"] if s["key"] == key), None)
            if found is None:
                raise ValueError(f"no saved goal set {key!r}")
            out = []
            for g in found["goals"]:
                if "file" in g:
                    try:
                        out.append({"tag": g["tag"], "source": g["source"], "data": (self.goal_dir / g["file"]).read_bytes()})
                    except OSError:
                        raise ValueError(f"saved goal image {g['file']} is gone from {self.goal_dir}") from None
                else:
                    out.append({"tag": g["tag"], "source": g["source"], "render": g["render"]})
            return out

    def goal_sets(self):
        """The saved sets for the page, newest first: {key, label}."""
        with self.lock:
            return [{"key": s["key"], "label": f"{s['saved']} · {len(s['goals'])} goal{'s' * (len(s['goals']) != 1)}: "
                     + ", ".join(g["source"] for g in s["goals"])
                     + (f" · {s['directive'][:50]}" if s.get("directive") else "")} for s in self.data["goal_sets"]]

    def set_advanced(self, advanced):
        with self.lock:
            self.data["advanced"] = {**ADVANCED, **(advanced or {})}
            self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        advanced = {k: v for k, v in (self.data.get("advanced") or {}).items() if ADVANCED.get(k) != v}
        tmp.write_text(json.dumps({**self.data, "advanced": advanced}, indent=1))
        tmp.replace(self.path)

    def remember(self, kind, value):
        """Put `value` first in the `kind` list (harness, endpoint.<backend>, model.<backend>,
        directive, repo_id) and keep it as that kind's last value."""
        if value in (None, ""):
            return
        with self.lock:
            items = [v for v in self.data["recent"].get(kind, []) if v != value]
            self.data["recent"][kind] = [value, *items][:RECENT]
            self.data["last"][kind] = value
            self.save()

    def set(self, key, value):
        with self.lock:
            self.data[key] = value
            self.save()


class Link:
    """A session on the harness (`agent` by default), reopened if it drops (the harness keeps
    the episode). One call at a time."""

    def __init__(self, address, client, timeout=1800, kind="agent"):
        self.address, self.client, self.timeout, self.kind = address, client, timeout, kind
        self.session, self.lock = None, threading.Lock()

    def call(self, method, *args):
        with self.lock:
            if self.session is None or not self.session.alive:
                self.session = wire.Session(self.address, self.kind, {"client": self.client}, timeout=self.timeout)
            return self.session.call(method, *args)

    def close(self):
        with self.lock:
            if self.session is not None:
                self.session.close()
                self.session = None


class Tunnel:
    """`ssh -N -L` to a port on the remote host's loopback, on a free local port."""

    def __init__(self, host, port):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.local = s.getsockname()[1]
        self.proc = subprocess.Popen(["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-L",
                                      f"{self.local}:127.0.0.1:{port}", host],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.local)) == 0:
                    return
            time.sleep(0.1)

    def close(self):
        self.proc.terminate()


class Job:
    """An agent_eval.sbatch job's harnesses, read from $OUT/logs/harness_ports on `host`
    ("task port" per line, rewritten as each group of tasks starts)."""

    def __init__(self, host, out):
        self.host, self.out, self.ports, self.tunnels, self.read_at = host, out, [], {}, 0.0
        self.lock = threading.Lock()

    def slot(self, k):
        with self.lock:
            if time.monotonic() - self.read_at > 5:
                text = subprocess.run(["ssh", self.host, f"cat {self.out}/logs/harness_ports"],
                                      capture_output=True, text=True, timeout=20).stdout
                self.ports = [line.split() for line in text.splitlines() if len(line.split()) == 2]
                self.read_at = time.monotonic()
            if k >= len(self.ports):
                raise ConnectionError("no harness in this slot yet")
            task, port = self.ports[k]
            if port not in self.tunnels:
                self.tunnels[port] = Tunnel(self.host, port)
            return task, f"127.0.0.1:{self.tunnels[port].local}"

    def close(self):
        for tunnel in self.tunnels.values():
            tunnel.close()


class Watcher:
    """One harness's `watch` session, polled on a thread: the latest frame of each camera (as
    JPEG), the state over the last CHART_SECONDS, the harness's flags, and the live log of the
    current episode with its images as data URLs. `address` may be a callable (a job slot)."""

    def __init__(self, address, name=None, poll_s=0.1):
        self.address, self.name, self.poll_s = address, name, poll_s
        self.lock = threading.Lock()
        self.frames, self.flags, self.entries, self.generation = {}, {}, [], None
        self.samples = deque()
        self.error, self.alive, self.about = "connecting", True, None
        self.thread = threading.Thread(target=self.run, name="gui-watch", daemon=True)
        self.thread.start()

    def run(self):
        session, cursor = None, 0
        while self.alive:
            try:
                if session is None or not session.alive:
                    address = self.address() if callable(self.address) else self.address
                    session = wire.Session(address, "watch", {"client": "gui", "jpeg_quality": FRAME_QUALITY}, timeout=15)
                    with self.lock:
                        self.about = dict(session.info or {})
                    self.generation, cursor = None, 0
                reply = session.call("watch", self.generation, cursor)
                now = time.time()
                with self.lock:
                    if reply.get("reset"):
                        self.entries = []
                    for entry in reply.get("entries") or []:
                        self.entries.append(self._entry(entry))
                    self.frames = {cam: jpeg_bytes(f) for cam, f in (reply.get("frames") or {}).items()} or self.frames
                    if reply.get("state"):
                        self.samples.append((now, reply["state"]))
                        while self.samples and now - self.samples[0][0] > CHART_SECONDS:
                            self.samples.popleft()
                    self.flags = {k: reply.get(k) for k in ("active", "pending", "compliant", "repo_id", "episode_index", "saving")}
                    self.error = None
                self.generation, cursor = reply["generation"], reply["cursor"]
                time.sleep(self.poll_s)
            except Exception as err:  # noqa: BLE001 - keep trying; the harness may not be up yet
                with self.lock:
                    self.error = f"not connected: {str(err)[:120]}"
                if session is not None:
                    try:
                        session.close()
                    except Exception:  # noqa: BLE001
                        pass
                session = None
                time.sleep(2.0)
        if session is not None:
            session.close()

    @staticmethod
    def _entry(entry):
        """A live-log entry for the page: images as data URLs, everything else as it came."""
        entry = dict(entry)
        if entry.get("images"):
            entry["images"] = [{"label": i.get("label"), "src": data_url(i.get("jpeg", i.get("image")))}
                               for i in entry["images"]]
        return json.loads(json.dumps(entry, default=str))

    def snapshot(self, cursor, generation, since):
        with self.lock:
            fresh = generation != self.generation or cursor > len(self.entries)
            entries = self.entries if fresh else self.entries[cursor:]
            samples = [(t, s) for t, s in self.samples if t > since]
            return {"generation": self.generation, "cursor": len(self.entries), "reset": fresh,
                    "entries": entries, "samples": samples, "flags": dict(self.flags), "error": self.error,
                    "cameras": list(self.frames), "about": self.about,
                    "name": self.name() if callable(self.name) else self.name}

    def frame(self, camera):
        with self.lock:
            return self.frames.get(camera)

    def close(self):
        self.alive = False


def endpoint_ok(backend, endpoint):
    """Whether the model can be reached: (ok, note)."""
    if backend == "claude":
        found = subprocess.run(["which", "claude"], capture_output=True, text=True).stdout.strip()
        return bool(found), found or "claude is not on PATH"
    if backend == "openrouter":
        try:
            openrouter_key()
        except RuntimeError as err:
            return False, str(err)
    try:
        with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=4) as resp:
            return resp.status == 200, f"HTTP {resp.status}"
    except Exception as err:  # noqa: BLE001 - only a dot on the page
        return False, str(err)[:160]


class App:
    """The GUI's state: the harness links, the watcher, the goals, the session history and the
    episode thread. Every page action is a method here, run under `lock`."""

    def __init__(self, settings, watch_only=False, watchers=None, panel_mm=None):
        self.settings, self.watch_only = settings, watch_only
        self.lock = threading.RLock()
        self.harness = self.episode_link = self.control = None
        self.watchers = list(watchers or [])
        self.about, self.dataset = None, None
        self.goals, self.goal_n = [], 0
        self.history = []
        self.phase, self.message = ("watching" if watch_only else "disconnected"), ""
        self.current = None
        self.stop_flag = threading.Event()
        self.health = {"harness": [False, "not connected"], "endpoint": [False, "not checked"]}
        self.repo_ids = []
        self.calibration = None
        self.panel_mm = panel_mm
        if not watch_only:
            threading.Thread(target=self._health_loop, name="gui-health", daemon=True).start()

    # connection

    def connect(self, harness):
        harness = str(harness or "").strip()
        if not harness:
            raise ValueError("give the harness address, host:port")
        with self.lock:
            if self.phase in ("running", "aborting"):
                raise RuntimeError("an episode is running")
            for link in (self.episode_link, self.control):
                if link is not None:
                    link.close()
            for watcher in self.watchers:
                watcher.close()
            self.harness = harness
            self.calibration = None
            self.episode_link = Link(harness, "gui")
            self.control = Link(harness, "gui", timeout=120, kind="control")
            self.about = self.control.call("describe")
            self.watchers = [Watcher(harness)]
            self.settings.remember("harness", harness)
            self.repo_ids = self._repo_ids()
            self.dataset = self.control.call("dataset_info")
            self.phase = "verdict" if self.about.get("pending") else ("busy" if self.about.get("episode_active") else "idle")
            self.message = "the last episode is waiting for its verdict" if self.phase == "verdict" else ""
            self.health["harness"] = [True, self.about.get("robot")]
            return self.about

    def _repo_ids(self):
        try:
            on_harness = list(self.control.call("datasets"))
        except Exception:  # noqa: BLE001
            on_harness = []
        recent = self.settings.data["recent"].get("repo_id", [])
        return {"harness": on_harness, "recent": recent}

    def _health_loop(self):
        while True:
            try:
                last = self.settings.data["last"]
                backend = last.get("backend", "llama")
                endpoint = last.get(f"endpoint.{backend}") or DEFAULT_ENDPOINT[backend]
                self.health["endpoint"] = list(endpoint_ok(backend, endpoint))
                if self.harness:
                    host, _, port = self.harness.rpartition(":")
                    with socket.create_connection((host, int(port)), timeout=3):
                        self.health["harness"] = [True, (self.about or {}).get("robot", "reachable")]
            except Exception as err:  # noqa: BLE001 - only a dot on the page
                if self.harness:
                    self.health["harness"] = [False, str(err)[:160]]
            time.sleep(5)

    def _need(self, *phases):
        if self.phase not in phases:
            raise RuntimeError(f"not now: the page is {self.phase}")

    # dataset, goals, posing

    def open_dataset(self, repo_id):
        with self.lock:
            self._need("idle")
            self.dataset = self.control.call("open_dataset", str(repo_id).strip())
            self.settings.remember("repo_id", self.dataset["repo_id"])
            self.repo_ids = self._repo_ids()
            return self.dataset

    def _goal_id(self):
        self.goal_n += 1
        return f"g{self.goal_n}"

    def capture(self, camera):
        with self.lock:
            self._need("idle")
            shot = self.control.call("capture", camera)
            self.goals.append({"id": self._goal_id(), "tag": f"goal, seen from {camera}", "source": f"capture:{camera}",
                               "capture": shot["id"], "data": bytes(shot["jpeg"]), "src": data_url(shot["jpeg"])})

    def upload(self, name, data_b64):
        from PIL import Image

        raw = base64.b64decode(data_b64.split(",", 1)[-1])
        with Image.open(io.BytesIO(raw)) as img:
            rgb = np.asarray(img.convert("RGB"))
        data = jpeg_bytes(rgb, 95)
        with self.lock:
            self.goals.append({"id": self._goal_id(), "tag": f"goal image {name}", "source": f"upload:{name}",
                               "jpeg": data, "data": data, "src": data_url(data)})

    def render_goal(self, camera):
        with self.lock:
            renders = [p.removeprefix("privileged.goal_image.") for p in (self.about or {}).get("provides") or []
                       if p.startswith("privileged.goal_image.")]
            if camera not in renders:
                raise ValueError(f"the robot renders no goal from {camera!r} (it renders: {renders or 'none'})")
            self.goals.append({"id": self._goal_id(), "tag": f"goal, rendered from {camera}", "source": f"render:{camera}",
                               "render": camera, "src": None})

    def load_goal_set(self, key):
        """Replace the goals with a saved set. Its images go to the harness as JPEG, the same
        bytes the model got when it was saved, so no capture on this harness is needed."""
        with self.lock:
            self._need("idle")
            self.goals = []
            for g in self.settings.goal_set(str(key)):
                if "data" in g:
                    self.goals.append({"id": self._goal_id(), "tag": g["tag"], "source": g["source"],
                                       "jpeg": g["data"], "data": g["data"], "src": data_url(g["data"])})
                else:
                    self.goals.append({"id": self._goal_id(), "tag": g["tag"], "source": g["source"],
                                       "render": g["render"], "src": None})

    def edit_goals(self, order, tags):
        with self.lock:
            by_id = {g["id"]: g for g in self.goals}
            self.goals = [by_id[i] for i in order if i in by_id]
            for g in self.goals:
                if g["id"] in tags:
                    g["tag"] = str(tags[g["id"]])

    def pose(self, on):
        with self.lock:
            self._need("idle")
            out = self.control.call("pose_by_hand", bool(on))
            self.about = {**(self.about or {}), "compliant": bool(out["compliant"])}
            return out

    def home(self):
        with self.lock:
            self._need("idle")
            out = self.control.call("home")
            self.about = {**(self.about or {}), "compliant": False}
            return out

    def calibrate(self, op, camera=None, u=None, v=None):
        """The calibration card (calibration.py): take a frame, click the end effector in it,
        undo, solve, save; each returns the card's frame (with its marks) and status line."""
        from .calibration import Calibration

        with self.lock:
            self._need("idle")
            camera = camera or (self.calibration.camera if self.calibration else None)
            if not camera:
                raise ValueError("pick a camera")
            if self.calibration is None or self.calibration.camera != camera:
                self.calibration = Calibration(self.control, camera)
            cal, message = self.calibration, ""
            if op == "take":
                cal.take()
                message = "click the point between the fingertips"
            elif op == "click":
                cal.click(float(u), float(v))
                message = "pose the arm somewhere else (another height too) and take the next frame"
            elif op == "undo":
                cal.undo()
            elif op == "solve":
                cal.solve()
                message = "take a frame anywhere: the pink cross should sit between the fingertips"
            elif op == "save":
                message = f"saved on the harness ({cal.save()}): the model has it from the next call on"
            elif op != "status":
                raise ValueError(f"unknown calibration step {op!r}")
            image = cal.view()
            return {"status": cal.status(), "message": message,
                    "src": None if image is None else "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes(image, 92)).decode()}

    def lens(self, op, camera=None, screen_width=None):
        """The lens card (Harness.lens_calibration). Start sizes the board from this screen:
        charuco.SQUARE_CSS CSS pixels a square, times the screen's width in mm (--panel-mm, or
        what macOS reports) over its width in CSS pixels (the page's screen.width)."""
        from thesis.utils.charuco import SQUARE_CSS

        if self.control is None:
            raise RuntimeError("connect to the harness first")
        if op == "status":
            return self.control.call("lens_calibration", "status")
        with self.lock:
            self._need("idle")
            square_mm = None
            if op == "start":
                if not screen_width:
                    raise ValueError("the page did not say how wide its screen is")
                panel = self.panel_mm or screen_width_mm()
                square_mm = SQUARE_CSS * panel / float(screen_width)
            return self.control.call("lens_calibration", op, camera, square_mm)

    # episodes

    def start(self, form):
        with self.lock:
            self._need("idle")
            if not self.harness:
                raise RuntimeError("connect to the harness first")
            directive = str(form.get("directive") or "").strip()
            if not directive:
                raise ValueError("write a directive")
            if (self.about or {}).get("record") and not (self.dataset or {}).get("repo_id"):
                raise RuntimeError("open a dataset first")
            backend = form.get("backend") or "llama"
            model = str(form.get("model") or DEFAULT_MODEL[backend]).strip()
            endpoint = str(form.get("endpoint") or DEFAULT_ENDPOINT[backend]).strip()
            advanced = {**ADVANCED, **(form.get("advanced") or {})}
            for kind, value in (("backend", backend), ("directive", directive), (f"model.{backend}", model),
                                (f"endpoint.{backend}", endpoint)):
                self.settings.remember(kind, value)
            self.settings.set_advanced(advanced)
            self.settings.remember_goals(directive, self.goals)
            goals = [{"tag": g["tag"], **{k: g[k] for k in ("capture", "jpeg", "render") if k in g}} for g in self.goals]
            self.form = dict(form)
            self.current = {"directive": directive, "goals": len(goals), "backend": backend, "model": model,
                            "started": time.time(), "turn": 0, "context": 0, "advanced": advanced}
            self.stop_flag.clear()
            self.phase, self.message = "running", ""
            threading.Thread(target=self._episode, name="gui-episode", daemon=True,
                             args=(directive, goals, backend, model, endpoint, advanced)).start()

    def _episode(self, directive, goals, backend, model, endpoint, advanced):
        player, chat = {"backend": backend, "model": model}, None
        if backend == "claude":
            player.update(weights=f"claude:{model}", run={"max_turns": int(advanced["max_turns"])})

        def log(line):
            with self.lock:
                if self.current is not None:
                    self.current["log"] = line

        try:
            if backend == "claude":
                from .claude_code import run_claude_episode

                rec = run_claude_episode(self.episode_link, self.control, self.harness, directive, goals, model=model,
                                         max_turns=int(advanced["max_turns"]), player=player,
                                         should_stop=self.stop_flag.is_set)
            else:
                chat = ChatClient(endpoint, model, advanced.get("sampling") or {}, backend=backend)
                rec = run_episode(self.episode_link, chat, directive, goals, token_budget=int(advanced["token_budget"]),
                                  max_turns=int(advanced["max_turns"]), max_text_only=int(advanced["max_text_only"]),
                                  max_reply_tokens=int(advanced["max_reply_tokens"]), log=log, stream=True,
                                  player=player, should_stop=self.stop_flag.is_set)
        except Exception as err:  # noqa: BLE001 - shown on the page; the harness may still hold the episode
            rec = {"end": "error", "error": repr(err)[:2000], "ended": {}, "robot_verdict": None, "calls": 0,
                   "context_tokens": 0, "episode_index": None}
        with self.lock:
            self.current = {**(self.current or {}), "rec": rec}
            if rec.get("error"):
                self.message = f"the episode hit an error: {rec['error'][:400]}"
            ended = rec.get("ended") or {}
            auto = None
            now = self.settings.data["advanced"]
            alone = not now["ask"] and rec["end"] not in ("aborted", "error")
            if now["judge"] and chat is not None and rec.get("messages") and ended.get("pending") and rec["end"] not in (
                    "aborted", "error"):
                self.current["judging"] = ThreadPoolExecutor(1).submit(judge_ended, chat, rec, log)
            if rec["end"] == "aborted":
                self.phase = "abort_choice"
            elif rec.get("robot_verdict") is not None:
                self.phase = "verdict"
                auto = ("success" if rec["robot_verdict"] else "fail"), "robot"
            elif ended.get("pending") and (self.about or {}).get("judge"):
                self.phase = "verdict"
                auto = ("skip", "nobody") if alone else None
            elif ended.get("pending"):
                self.phase = "verdict"
                auto = "skip", "operator"
            else:
                self.phase = "idle"
        # outside the lock: the save takes a while and the page keeps polling state() meanwhile
        if auto is not None:
            self.verdict(*auto)
            if alone:
                self.start({**self.form, "advanced": self.settings.data["advanced"]})

    def abort(self):
        with self.lock:
            self._need("running")
            self.stop_flag.set()
            self.phase = "aborting"
        try:
            self.control.call("interrupt")
        except Exception as err:  # noqa: BLE001 - the flag still ends the episode at the next turn
            self.message = f"could not interrupt the running call: {err!r}"

    def verdict(self, choice, by="operator"):
        """success / fail / skip after an episode; after an abort also discard. The harness
        saves the episode meanwhile, phase "saving", without the page's lock, so state() and
        the save's progress (the watcher's `saving` flag) keep updating."""
        with self.lock:
            self._need("verdict", "abort_choice")
            if choice == "discard" and self.phase != "abort_choice":
                raise RuntimeError("discard is offered after an abort only")
            back, self.phase = self.phase, "saving"
            judging = (self.current or {}).get("judging")
        judgement = None
        try:
            if choice == "discard":
                self.control.call("discard_episode")
                saved, label = {"episode_index": None}, "discarded"
            else:
                value = {"success": True, "fail": False, "skip": None}[choice]
                judgement = judging.result() if judging is not None else None
                saved = self.control.call("finish_episode", value, *([pieces(json.dumps(judgement))] if judgement else []))
                label = {"success": "success", "fail": "failure", "skip": "no verdict"}[choice]
                if by == "robot":
                    label += " (robot)"
        except Exception:
            with self.lock:
                self.phase = back
            raise
        with self.lock:
            rec = (self.current or {}).get("rec") or {}
            current = self.current or {}
            self.history.append({"repo_id": (self.dataset or {}).get("repo_id"), "episode_index": saved.get("episode_index"),
                                 "directive": current.get("directive"), "goals": current.get("goals"),
                                 "end": rec.get("end"), "verdict": label, "judge": (judgement or {}).get("verdict"), "turns": rec.get("calls"),
                                 "context": rec.get("context_tokens"),
                                 "wall_s": round(time.time() - current["started"], 1) if current.get("started") else None,
                                 "model": f"{current.get('backend')}/{current.get('model')}" if current else None})
            try:
                self.dataset = self.control.call("dataset_info")
            except Exception:  # noqa: BLE001
                pass
            self.current, self.phase = None, "idle"
            self.message = "reset the scene, then press Next episode" if not self._self_resetting() else ""
            if rec.get("judge_error"):
                self.message = f"the judge failed: {rec['judge_error'][:300]}. {self.message}"

    def _self_resetting(self):
        return "privileged.reset_scene" in ((self.about or {}).get("provides") or [])

    def set_advanced(self, advanced):
        self.settings.set_advanced(advanced)

    def set_model(self, backend, endpoint, model):
        """Remember the model fields as they are edited, so the reachability dot follows them."""
        if backend not in DEFAULT_ENDPOINT:
            raise ValueError(f"no backend {backend!r}")
        self.settings.remember("backend", backend)
        self.settings.remember(f"endpoint.{backend}", str(endpoint or "").strip())
        self.settings.remember(f"model.{backend}", str(model or "").strip())
        self.health["endpoint"] = [False, "checking"]

    # the page

    def state(self):
        with self.lock:
            current = None
            if self.current is not None:
                current = {k: v for k, v in self.current.items() if k not in ("rec", "judging")}
                current["elapsed_s"] = round(time.time() - self.current["started"], 1)
                judging = self.current.get("judging")
                current["judging"] = judging is not None and not judging.done()
                rec = self.current.get("rec")
                if rec:
                    current["end"] = rec.get("end")
            about = self.about
            flags = self.watchers[0].flags if about and self.watchers else {}
            if flags:
                about = {**about, "compliant": bool(flags.get("compliant")), "pending": bool(flags.get("pending")),
                         "episode_active": bool(flags.get("active")), "saving": flags.get("saving")}
            return {"phase": self.phase, "message": self.message, "harness": self.harness, "about": about,
                    "dataset": self.dataset, "repo_ids": self.repo_ids, "watch_only": self.watch_only,
                    "goals": [{k: g[k] for k in ("id", "tag", "source", "src")} for g in self.goals],
                    "history": list(self.history), "current": current, "health": dict(self.health),
                    "goal_sets": self.settings.goal_sets(),
                    "settings": {"recent": self.settings.data["recent"], "last": self.settings.data["last"],
                                 "advanced": self.settings.data["advanced"]},
                    "defaults": {"endpoint": DEFAULT_ENDPOINT, "model": DEFAULT_MODEL},
                    "slots": [w.name() if callable(w.name) else (w.name or self.harness) for w in self.watchers]}

    def watch(self, slot, cursor, generation, since):
        if slot >= len(self.watchers):
            return {"error": "not connected", "entries": [], "samples": [], "cameras": [], "flags": {}}
        return self.watchers[slot].snapshot(cursor, generation, since)

    def frame(self, slot, camera):
        return self.watchers[slot].frame(camera) if slot < len(self.watchers) else None


ACTIONS = {
    "connect": lambda app, b: app.connect(b.get("harness")),
    "dataset": lambda app, b: app.open_dataset(b.get("repo_id")),
    "capture": lambda app, b: app.capture(b.get("camera")),
    "upload": lambda app, b: app.upload(b.get("name") or "image", b.get("data") or ""),
    "render": lambda app, b: app.render_goal(b.get("camera")),
    "goals": lambda app, b: app.edit_goals(b.get("order") or [], b.get("tags") or {}),
    "goal_set": lambda app, b: app.load_goal_set(b.get("key")),
    "pose": lambda app, b: app.pose(b.get("on")),
    "home": lambda app, b: app.home(),
    "calibrate": lambda app, b: app.calibrate(b.get("op"), b.get("camera"), b.get("u"), b.get("v")),
    "lens": lambda app, b: app.lens(b.get("op"), b.get("camera"), b.get("screen_width")),
    "start": lambda app, b: app.start(b),
    "abort": lambda app, b: app.abort(),
    "verdict": lambda app, b: app.verdict(b.get("choice")),
    "advanced": lambda app, b: app.set_advanced(b.get("advanced")),
    "model": lambda app, b: app.set_model(b.get("backend"), b.get("endpoint"), b.get("model")),
}


def screen_width_mm():
    """The main display's physical width in mm, as macOS reports it (CoreGraphics)."""
    script = 'ObjC.import("CoreGraphics"); $.CGDisplayScreenSize($.CGMainDisplayID()).width'
    try:
        out = subprocess.run(["osascript", "-l", "JavaScript", "-e", script], capture_output=True, text=True, timeout=10, check=False)
        width = float(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        raise RuntimeError("cannot read the screen's width from the OS; start the GUI with --panel-mm") from err
    if not 100 < width < 2000:
        raise RuntimeError(f"the OS reports a {width} mm wide screen; start the GUI with --panel-mm")
    return width


def make_handler(app):
    html = page(watch_only=app.watch_only).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value, status=200):
            self._send(json.dumps(value, default=str).encode(), "application/json", status)

        def do_GET(self):
            from urllib.parse import parse_qs, urlparse

            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self._send(html, "text/html; charset=utf-8")
                elif url.path == "/board":
                    self._send(board_page().encode(), "text/html; charset=utf-8")
                elif url.path.startswith("/external/") and url.path[len("/external/"):] in EXTERNAL:
                    body, content_type = EXTERNAL[url.path[len("/external/"):]]
                    self._send(body, content_type)
                elif url.path == "/api/state":
                    self._json(app.state())
                elif url.path == "/api/watch":
                    self._json(app.watch(int(q.get("slot", 0)), int(q.get("cursor", 0)),
                                         q.get("generation") and int(q["generation"]), float(q.get("since", 0))))
                elif url.path == "/api/frame":
                    data = app.frame(int(q.get("slot", 0)), q.get("camera"))
                    if data is None:
                        self.send_error(404)
                    else:
                        self._send(data, "image/jpeg")
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            name = self.path.split("?", 1)[0].removeprefix("/api/")
            if app.watch_only or name not in ACTIONS:
                self.send_error(404)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                result = ACTIONS[name](app, body)
                self._json({"ok": True, "result": result})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as err:  # noqa: BLE001 - shown on the page
                message = str(err) or repr(err)
                self._json({"ok": False, "error": message[:3000]}, 400)

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1", help="where the page is served (default: this machine only)")
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--watch", nargs="+", metavar="HOST:PORT", help="only watch these harnesses")
    p.add_argument("--ssh", help="only watch an agent_eval.sbatch job on this host")
    p.add_argument("--out", help="the job's OUT directory on that host")
    p.add_argument("--slots", type=int, default=2, help="harnesses the job runs at once (its PAR)")
    p.add_argument("--panel-mm", type=float, help="width of the screen that shows the lens card's board, in mm "
                                                     "(default: what macOS reports for the main display)")
    a = p.parse_args(argv)
    settings = Settings()
    job = None
    if a.ssh:
        if not a.out:
            p.error("--ssh needs --out")
        job = Job(a.ssh, a.out)
        watchers = []
        for k in range(a.slots):
            names = {"task": f"slot {k}"}

            def address(k=k, names=names):
                names["task"], addr = job.slot(k)
                return addr

            watchers.append(Watcher(address, name=lambda names=names: names["task"]))
        app = App(settings, watch_only=True, watchers=watchers)
    elif a.watch:
        app = App(settings, watch_only=True, watchers=[Watcher(addr, name=addr) for addr in a.watch])
    else:
        app = App(settings, panel_mm=a.panel_mm)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    server.daemon_threads = True
    shown = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"agent GUI: http://{shown}:{a.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for watcher in app.watchers:
            watcher.close()
        if job is not None:
            job.close()


if __name__ == "__main__":
    main()
