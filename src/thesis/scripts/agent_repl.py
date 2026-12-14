#!/usr/bin/env python3
"""A terminal REPL on the robot agent harness: drive the arm by typing the same Python an
agent would send through `execute_code` (contract: experiments/agent/api.py).

Type Python over one or more lines and submit it with a blank line. A line starting with
`:` is a command and runs at once:

    :dataset REPO_ID                       record into this dataset (HF_LEROBOT_HOME/<repo id>)
    :start [--goal GOAL]... DIRECTIVE...   start an episode: the directive in words, with goal
                                           images in order, each an image file, camera:<cam>
                                           (captured now) or render:<cam> (a sim's own),
                                           optionally =<tag>
    :end [summary]                         end the episode without done() (an abort)
    :verdict yes|no|skip|discard           save the ended episode with its verdict, or drop it
    :stop                                  halt motion, hold where the arm is
    :status                                one status line
    :doc                                   the namespace doc (what code can call)
    :load file.py                          send a file's contents as code
    :quit                                  close the session (the episode stays on the server)

Every image a call returns is saved under --images-dir and its path printed.

    python -m thesis.scripts.agent_repl                          # localhost:8765
    python -m thesis.scripts.agent_repl --server eryk-pc:8765 --open-images
    python -m thesis.scripts.agent_repl --repo-id local/scratch \
        --start "Make the scene look like the goal image." --goal render:zed_left
"""

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from thesis.experiments.agent.runner import parse_goal
from thesis.utils.wire import ProtocolError, Session

try:
    import readline  # noqa: F401 - line editing and history for input()
except ImportError:
    pass

TTY = sys.stdout.isatty()


def red(text):
    return f"\033[31m{text}\033[0m" if TTY else text


class Repl:
    def __init__(self, args):
        self.args = args
        self.images_dir = Path(args.images_dir or tempfile.mkdtemp(prefix="agent_repl_"))
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.counter = 0
        self.session = None
        self.active = False

    def connect(self):
        self.session = Session(self.args.server, "agent", {"client": "repl"}, timeout=900.0)
        info = self.session.info
        self.active = bool(info.get("episode_active"))
        print(f"connected to {self.args.server}: robot {info.get('robot')}, cameras {info.get('cameras')}, "
              f"{info.get('fps')} fps, episode {'active' if self.active else 'none'}")
        print(f"images go to {self.images_dir}")

    def call(self, method, *args):
        """Run one call on a worker thread so Ctrl-C cannot desync the link. Returns
        (ok, result)."""
        box = {}

        def work():
            try:
                box["result"] = self.session.call(method, *args)
            except BaseException as err:  # noqa: BLE001 - handed back to the main thread
                box["error"] = err

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        interrupted = False
        while worker.is_alive():
            try:
                worker.join(0.2)
            except KeyboardInterrupt:
                if interrupted:
                    print("\nabandoning the call and dropping the link; reconnect once the server is free")
                    self.session._drop()
                    return False, None
                interrupted = True
                print("\nthe call keeps running on the server; stop motion from the server console. "
                      "Waiting for its reply (Ctrl-C again to drop the link).")
        err = box.get("error")
        if err is None:
            return True, box.get("result")
        if isinstance(err, ProtocolError):
            print(red(f"server error:\n{err}"))
        elif isinstance(err, ConnectionError | OSError):
            print(red(f"link lost: {err}"))
        else:
            print(red(f"{type(err).__name__}: {err}"))
        return False, None

    def offer_reconnect(self):
        """True to keep going (reconnected or retry), False when the user declines."""
        if input("link closed; reconnect? [Y/n] ").strip().lower() not in ("", "y", "yes"):
            return False
        try:
            self.connect()
        except (OSError, ConnectionError, ProtocolError) as err:
            print(red(f"reconnect failed (the server may still be busy with the last call): {err}"))
        return True

    def save_images(self, images):
        for item in images or []:
            self.counter += 1
            label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(item.get("label", "image")))
            path = self.images_dir / f"{self.counter:04d}_{label}.jpg"
            path.write_bytes(bytes(item["jpeg"]))
            print(f"  image {item.get('label')}: {path}")
            if self.args.open_images:
                opener = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def goal(self, spec):
        import io

        from PIL import Image

        goal = parse_goal(spec)
        if "camera" in goal:
            ok, shot = self.call("capture", goal.pop("camera"))
            if not ok:
                raise ValueError(f"could not capture {spec!r}")
            goal["capture"] = shot["id"]
        elif "file" in goal:
            buf = io.BytesIO()
            with Image.open(goal.pop("file")) as img:
                img.convert("RGB").save(buf, format="JPEG", quality=95)
            goal["jpeg"] = buf.getvalue()
        return goal

    def start(self, rest):
        parts = shlex.split(rest)
        goals = []
        while len(parts) >= 2 and parts[0] == "--goal":
            goals.append(self.goal(parts[1]))
            parts = parts[2:]
        if not parts:
            print(red("usage: :start [--goal GOAL]... DIRECTIVE..."))
            return
        ok, obs = self.call("start_episode", " ".join(parts), goals, None, None, {"backend": "repl"})
        if ok:
            self.active = True
            print(f"episode {obs.get('episode_index')} started\n{obs.get('text', '')}")
            self.save_images(obs.get("images"))

    def execute(self, code):
        ok, res = self.call("execute_code", code)
        if not ok:
            return
        if res.get("output"):
            print(res["output"].rstrip())
        if res.get("error"):
            print(red(res["error"].rstrip()))
        print(f"[{res.get('elapsed_s', 0):.1f} s] {res.get('status', '')}")
        self.save_images(res.get("images"))
        self.active = bool(res.get("episode_active"))
        if res.get("done"):
            print(f"episode ended: success={res.get('success')} summary={res.get('summary')!r}; "
                  f"{(res.get('ended') or {})}\n:verdict yes|no|skip|discard saves or drops it")

    def end(self, rest):
        ok, ended = self.call("end_episode", None, rest.strip() or None)
        if ok:
            self.active = False
            print(f"ended: {ended}\n:verdict yes|no|skip|discard saves or drops it")

    def verdict(self, rest):
        word = rest.strip().lower()
        if word == "discard":
            ok, out = self.call("discard_episode")
        elif word in ("yes", "no", "skip"):
            ok, out = self.call("finish_episode", {"yes": True, "no": False, "skip": None}[word])
        else:
            print(red("usage: :verdict yes|no|skip|discard"))
            return
        if ok:
            print(out)

    def command(self, line):
        name, _, rest = line[1:].strip().partition(" ")
        rest = rest.strip()
        if name == "start":
            self.start(rest)
        elif name == "end":
            self.end(rest)
        elif name == "verdict":
            self.verdict(rest)
        elif name == "dataset":
            ok, info = self.call("open_dataset", rest)
            if ok:
                print(f"recording into {info['repo_id']}: {info['episodes']} episodes")
        elif name in ("stop", "status"):
            ok, text = self.call(name)
            if ok:
                print(text)
        elif name == "doc":
            print(self.session.info.get("namespace", ""))
        elif name == "load":
            self.execute(Path(rest).expanduser().read_text())
        elif name == "quit":
            raise EOFError
        else:
            print("commands: :dataset :start :end :verdict :stop :status :doc :load :quit")

    def read_block(self):
        lines = [input(f"agent[{'episode' if self.active else 'idle'}]> ")]
        if lines[0].startswith(":"):
            return lines[0]
        while lines[-1].strip():
            lines.append(input("... "))
        return "\n".join(lines).strip()

    def run(self):
        self.connect()
        if self.args.repo_id:
            self.command(f":dataset {self.args.repo_id}")
        if self.args.start:
            goals = "".join(f"--goal {shlex.quote(g)} " for g in self.args.goal)
            self.start(goals + shlex.quote(self.args.start))
        while True:
            try:
                if not self.session.alive:
                    if not self.offer_reconnect():
                        break
                    continue
                block = self.read_block()
                if block.startswith(":"):
                    self.command(block)
                elif block:
                    self.execute(block)
            except KeyboardInterrupt:
                print()
            except EOFError:
                break
            except (OSError, ValueError, IndexError) as err:
                print(red(f"{type(err).__name__}: {err}"))
        self.session.close()
        print("bye")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="localhost:8765", help="harness server host:port")
    p.add_argument("--images-dir", default=None, help="where returned images are saved (default: a new temp dir)")
    p.add_argument("--open-images", action="store_true", help="open each saved image (open / xdg-open)")
    p.add_argument("--start", default=None, metavar="DIRECTIVE", help="start an episode right away with this directive")
    p.add_argument("--repo-id", default=None, help="the dataset to record into (:dataset)")
    p.add_argument("--goal", action="append", default=[], help="a goal for --start, repeatable (as :start --goal)")
    Repl(p.parse_args()).run()


if __name__ == "__main__":
    main()
