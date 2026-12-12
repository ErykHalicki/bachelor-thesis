"""Watch agent episodes live, drawn like the recorded videos (scripts/agent_video.py): the
model's two cameras on the left, and on the right its reasoning, reply and code streaming in,
each call's output, and the images it was shown set into the text.

    python -m thesis.debug.agent_live HOST:PORT [HOST:PORT ...]
    python -m thesis.debug.agent_live --ssh pc --out ~/School/thesis/scratch/agent_eval/run

Each address is a harness server (experiments/agent/server.py); the viewer opens its `watch`
session, one window per harness. With --ssh and --out it follows an agent_eval.sbatch job
instead: it reads the job's $OUT/logs/harness_ports on that host, tunnels to each harness
over ssh, and moves on to the next tasks when the job starts them. The reply streams token by
token when the runner runs with --stream (the sbatch's default); otherwise each turn appears
whole when it ends. Keys: q or Esc quits. --snapshot DIR saves each window every few seconds;
--headless draws without windows (with --snapshot, for checking it on a machine with no
display).
"""

import argparse
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from thesis.utils import wire
from thesis.utils.agent_view import (CAM_H, CAM_W, HEADER_LINES, LINE_H, MARGIN, PANEL_W, Glyphs, Views, load_font,
                                     result_chunks)

ROWS_CAMS = 2


class Transcript:
    """The text panel's contents, built from the harness's live log as it arrives."""

    def __init__(self, font):
        self.font, self.text = font, Glyphs(font)
        self.clear()

    def clear(self):
        self.chunks, self.wrapped = [], {}
        self.header, self.turn, self.state, self.t0, self.t_end = "waiting for an episode", 0, "idle", None, None
        self.open_turn, self.streamed = False, set()

    def add(self, style, text, grow=False):
        if grow and self.chunks and self.chunks[-1][0] == style and self.chunks[-1][2]:
            self.chunks[-1][1] += text
        else:
            self.chunks.append([style, text, grow])

    def close(self):
        if self.chunks:
            self.chunks[-1][2] = False

    def views(self, images):
        row = [(item["label"], lambda image=np.asarray(item["image"]): image, np.asarray(item["image"]).shape[1::-1])
               for item in images or []]
        if row:
            self.chunks.append(["image", Views(row, self.font), False])

    def begin_turn(self):
        if not self.open_turn:
            self.turn += 1
            self.close()
            self.add("rule", f"-- turn {self.turn} " + "-" * 60)
            self.open_turn, self.streamed = True, set()
        self.state = "generating"

    def apply(self, entry, name):
        kind = entry.get("kind")
        if kind == "start":
            self.clear()
            task = str(entry.get("task") or "")
            self.header = f"{name} · seed {entry.get('seed')} · {task.splitlines()[0] if task else ''}"[:92]
            self.views(entry.get("images"))
            self.t0, self.state = time.monotonic(), "generating"
        elif kind == "turn":
            self.open_turn = False
            self.begin_turn()
        elif kind == "delta":
            self.begin_turn()
            style = entry["style"]
            if style == "code" and "code" not in self.streamed:
                self.close()
                self.add("rule", "> execute_code")
            elif style not in self.streamed and self.chunks and self.chunks[-1][0] != style:
                self.close()
            self.streamed.add(style)
            self.add(style, entry["text"], grow=True)
        elif kind == "restart":
            self.close()
            self.add("dim", "(the model request failed; retrying)")
            self.streamed = set()
        elif kind == "message":
            if entry.get("role") == "assistant":
                self.begin_turn()
                for style, key in (("reasoning", "reasoning"), ("content", "content")):
                    if entry.get(key) and style not in self.streamed:
                        self.close()
                        self.add(style, str(entry[key]).strip("\n"))
            elif entry.get("content"):
                self.close()
                self.add("dim", str(entry["content"]))
                self.open_turn = False
        elif kind == "code":
            self.begin_turn()
            if "code" not in self.streamed:
                self.close()
                self.add("rule", "> execute_code")
                self.add("code", str(entry.get("code") or ""))
            self.close()
            self.state = "executing"
        elif kind == "result":
            self.close()
            for style, text in result_chunks(entry):
                self.add(style, text)
            self.views(entry.get("images"))
            self.open_turn, self.state = False, "generating"
        elif kind == "end":
            self.close()
            verdict = "SUCCESS" if entry.get("task_success") else "FAIL"
            self.add("rule", "-" * 72)
            self.add("content" if entry.get("task_success") else "error",
                     f"{verdict}: {entry.get('summary') or 'episode ended'}")
            self.state, self.t_end = verdict, time.monotonic()

    def lines(self, rows):
        """The last `rows` display lines, newest last: (style, text) or ("image", (Views, k))."""
        out = []
        for n in range(len(self.chunks) - 1, -1, -1):
            style, text, _ = self.chunks[n]
            if style == "image":
                chunk_lines = [(style, (text, k)) for k in range(text.rows)]
            else:
                if self.wrapped.get(n, (None,))[0] != len(text):
                    self.wrapped[n] = (len(text), [(style, piece) for piece, _ in self.text.wrap(text)])
                chunk_lines = self.wrapped[n][1]
            out[:0] = chunk_lines
            if len(out) >= rows:
                break
        return out[-rows:]

    def render(self, height, connection):
        image = np.zeros((height, PANEL_W, 3), np.uint8)
        top = MARGIN + HEADER_LINES * LINE_H
        rows = (height - top - MARGIN) // LINE_H
        self.text.write(image, 0, 0, self.header, "task")
        clock = ((self.t_end or time.monotonic()) - self.t0) if self.t0 else 0.0
        status = f"turn {self.turn} · {int(clock // 60)}:{int(clock % 60):02d} · {self.state}"
        self.text.write(image, MARGIN + LINE_H, 0, status if connection is None else connection, "rule")
        for row, (style, text) in enumerate(self.lines(rows)):
            y = top + row * LINE_H
            if style == "image":
                strip = text[0].strip(text[1])
                image[y:y + LINE_H, MARGIN:MARGIN + strip.shape[1]] = strip
            else:
                self.text.write(image, y, 0, text, style)
        return image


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


class Watcher:
    """One harness: polls its `watch` session on a thread; `canvas()` draws the window."""

    def __init__(self, name, address, poll_s, font):
        self.name, self.address, self.poll_s = name, address, poll_s
        self.transcript, self.frames, self.lock = Transcript(font), {}, threading.Lock()
        self.connection, self.alive = "connecting", True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        session, generation, cursor = None, None, 0
        while self.alive:
            try:
                if session is None or not session.alive:
                    address = self.address() if callable(self.address) else self.address
                    session = wire.Session(address, "watch", {"client": "agent_live", "jpeg_quality": 85},
                                           timeout=15)
                    generation = None
                reply = session.call("watch", generation, cursor)
                with self.lock:
                    if reply["reset"]:
                        self.transcript.clear()
                    for entry in reply["entries"]:
                        self.transcript.apply(entry, self.name() if callable(self.name) else self.name)
                    self.frames = reply.get("frames") or self.frames
                    self.connection = None
                generation, cursor = reply["generation"], reply["cursor"]
                time.sleep(self.poll_s)
            except Exception as err:  # noqa: BLE001 - keep trying; the harness may not be up yet
                with self.lock:
                    self.connection = f"not connected: {str(err)[:80]}"
                session = None
                time.sleep(2.0)
        if session is not None:
            session.close()

    def canvas(self):
        height = CAM_H * ROWS_CAMS
        out = np.zeros((height, CAM_W + PANEL_W, 3), np.uint8)
        with self.lock:
            for n, frame in enumerate(list(self.frames.values())[:ROWS_CAMS]):
                out[n * CAM_H:(n + 1) * CAM_H, :CAM_W] = fit(np.asarray(frame))
            out[:, CAM_W:] = self.transcript.render(height, self.connection)
        return out


def fit(frame):
    import cv2

    if frame.shape[:2] == (CAM_H, CAM_W):
        return frame
    return cv2.resize(frame, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("addresses", nargs="*", help="harness servers, HOST:PORT")
    parser.add_argument("--ssh", help="follow an agent_eval.sbatch job on this host")
    parser.add_argument("--out", help="the job's OUT directory on that host")
    parser.add_argument("--slots", type=int, default=2, help="harnesses the job runs at once (its PAR)")
    parser.add_argument("--scale", type=float, default=0.8, help="window size")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--snapshot", help="save each window here every few seconds")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    font = load_font()
    job = None
    if args.ssh:
        if not args.out:
            parser.error("--ssh needs --out")
        job = Job(args.ssh, args.out)
        watchers = []
        for k in range(args.slots):
            names = {"task": f"slot {k}"}

            def address(k=k, names=names):
                names["task"], addr = job.slot(k)
                return addr

            watchers.append(Watcher(lambda names=names: names["task"], address, 1 / args.fps, font))
    else:
        if not args.addresses:
            parser.error("give harness addresses, or --ssh and --out")
        watchers = [Watcher(a, a, 1 / args.fps, font) for a in args.addresses]
    import cv2
    if args.snapshot:
        Path(args.snapshot).mkdir(parents=True, exist_ok=True)
    saved = 0.0
    try:
        while True:
            for n, watcher in enumerate(watchers):
                canvas = watcher.canvas()
                if args.snapshot and time.monotonic() - saved > 3:
                    from PIL import Image

                    Image.fromarray(canvas).save(Path(args.snapshot) / f"window{n}.jpg", quality=90)
                if not args.headless:
                    size = (round(canvas.shape[1] * args.scale), round(canvas.shape[0] * args.scale))
                    shown = cv2.resize(canvas, size, interpolation=cv2.INTER_AREA)
                    cv2.imshow(f"agent {n}", cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
            if args.snapshot and time.monotonic() - saved > 3:
                saved = time.monotonic()
            if args.headless:
                time.sleep(1 / args.fps)
            elif cv2.waitKey(max(1, int(1000 / args.fps))) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        for watcher in watchers:
            watcher.alive = False
        if job is not None:
            job.close()


if __name__ == "__main__":
    main()
