"""Render recorded agent episodes as videos with the model's output streamed beside the cameras.

    python -m thesis.scripts.agent_video OUT_DIR ROOT [ROOT ...] [--speed 2] [--episodes 0 4] [--jobs 8] [--encoder x264|nvenc|videotoolbox]

Each ROOT is a dataset recorded by the harness plus the runner's rollouts.jsonl (its per-turn
timings). One mp4 per episode: two cameras stacked on the left (the first two recorded, skipping
the right image of a stereo pair), a text panel on the right. The
timeline is wall-clock: while the model generates, the cameras hold their last frame and the
reasoning, reply and code appear at the recorded token rate; the call's frames then play at the
robot's rate and the tool result is printed when they end. The images the model was given sit
in the text where it got them: the goal and the first frames under the task, and every show()
view (crops included) under its call's result. Needs ffmpeg on PATH.
"""

import argparse
import bisect
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from thesis.datasets.agent_transcripts import _shown_frame
from thesis.utils.agent_view import (CAM_H, CAM_W, FONT_SIZE, HEADER_LINES, LINE_H, MARGIN, PANEL_W, Glyphs, Views,
                                     call_code, load_font, parse_result, result_chunks, split_reasoning)

HOLD_S = 6.0
ENCODERS = {"x264": ["-c:v", "libx264", "-crf", "26", "-preset", "veryfast"],
            "nvenc": ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "30", "-b:v", "0"],
            "videotoolbox": ["-c:v", "h264_videotoolbox", "-b:v", "1500k"]}


def episode_turns(rows):
    """[(frame of the reply, reasoning, content, code, frame of the result, result content)]"""
    events = [(frame, ev) for frame, evs in rows for ev in evs]
    turns, task, i = [], "", 0
    while i < len(events):
        frame, ev = events[i]
        role = ev.get("role")
        if role == "user" and not task:
            task = (ev.get("content") or "").split("\n")[0]
        if role == "assistant":
            content, calls = ev.get("content"), ev.get("tool_calls")
            if not calls and i + 1 < len(events) and events[i + 1][1].get("role") == "assistant" \
                    and events[i + 1][1].get("tool_calls"):
                i += 1
                calls = events[i][1]["tool_calls"]
            reasoning, reply = split_reasoning(content)
            turn = {"frame": frame, "reasoning": reasoning, "content": reply, "code": call_code(calls),
                    "result_frame": frame, "result": None}
            if calls and i + 1 < len(events) and events[i + 1][1].get("role") == "tool":
                i += 1
                turn["result_frame"], turn["result"] = events[i][0], parse_result(events[i][1].get("content"))
            turns.append(turn)
        i += 1
    return task, turns


def build_timeline(turns, timings, fps, views):
    """Text chunks (style, text, t0, t1) and camera segments (t0, t1, frame0, frame1).
    `views(refs, frame)` is the image row for a result's `shown` list, or None."""
    chunks, cams, t = [], [], 0.0
    for n, turn in enumerate(turns):
        timing = timings[n] if n < len(timings) else {}
        streamed = [(s, turn[k]) for s, k in (("reasoning", "reasoning"), ("content", "content"), ("code", "code"))
                    if turn[k]]
        chars = sum(len(text) for _, text in streamed)
        gen = float(timing.get("gen_s") or chars / 150.0)
        rate, tokens = timing.get("gen_tok_s"), timing.get("completion_tokens")
        writing = min(gen, tokens / rate) if rate and tokens else gen
        chunks.append(("rule", f"-- turn {n + 1} " + "-" * 60, t, t))
        cams.append((t, t + gen, turn["frame"], turn["frame"]))
        t += gen - writing
        for style, text in streamed:
            span = writing * len(text) / max(chars, 1)
            if style == "code":
                chunks.append(("rule", "> execute_code", t, t))
            chunks.append((style, text, t, t + span))
            t += span
        moved = (turn["result_frame"] - turn["frame"]) / fps
        if moved > 0:
            cams.append((t, t + moved, turn["frame"], turn["result_frame"]))
            t += moved
        if turn["result"] is not None:
            for style, text in result_chunks(turn["result"]):
                chunks.append((style, text, t, t))
            row = views(turn["result"].get("shown") or [], turn["result_frame"])
            if row is not None:
                chunks.append(("image", row, t, t))
    return chunks, cams, t


class Panel:
    """The text panel, drawn one character at a time from a cache of glyphs."""

    def __init__(self, chunks, header, height, font):
        self.text = Glyphs(font)
        self.top = MARGIN + HEADER_LINES * LINE_H
        self.rows = (height - self.top - MARGIN) // LINE_H
        self.starts = [c[2] for c in chunks]
        self.chunks, self.lines, self.first = chunks, [], []
        for style, text, _, _ in chunks:
            self.first.append(len(self.lines))
            if style == "image":
                self.lines += [(style, (text, k), 0) for k in range(text.rows)]
            else:
                self.lines += [(style, piece, offset) for piece, offset in self.text.wrap(text)]
        self.first.append(len(self.lines))
        self.image = np.zeros((height, PANEL_W, 3), np.uint8)
        self.line, self.column, self.row, self.status = 0, 0, 0, None
        self.write(0, 0, header, "task")

    def write(self, y, column, text, style):
        self.text.write(self.image, y, column, text, style)

    def visible(self, t):
        c = bisect.bisect_right(self.starts, t) - 1
        if c < 0:
            return 0, 0
        style, text, t0, t1 = self.chunks[c]
        if style == "image":
            return self.first[c + 1], 0
        shown = len(text) if t >= t1 or t1 <= t0 else int(len(text) * (t - t0) / (t1 - t0))
        last = self.first[c]
        for k in range(self.first[c], self.first[c + 1]):
            if self.lines[k][2] <= shown:
                last = k
        return last + 1, max(0, shown - self.lines[last][2])

    def render(self, t, status):
        count, cut = self.visible(t)
        body = self.image[self.top:self.top + self.rows * LINE_H]
        while self.line < count:
            style, text, _ = self.lines[self.line]
            y = self.top + self.row * LINE_H
            upto = 1 if style == "image" else len(text) if self.line < count - 1 else min(cut, len(text))
            if upto > self.column and style == "image":
                strip = text[0].strip(text[1])
                self.image[y:y + LINE_H, MARGIN:MARGIN + strip.shape[1]] = strip
            elif upto > self.column:
                self.write(y, self.column, text[self.column:upto], style)
            self.column = max(self.column, upto)
            if self.line == count - 1:
                break
            self.line, self.column = self.line + 1, 0
            if self.row < self.rows - 1:
                self.row += 1
            else:
                body[:-LINE_H] = body[LINE_H:]
                body[-LINE_H:] = 0
        if status != self.status:
            self.image[MARGIN + LINE_H:MARGIN + 2 * LINE_H] = 0
            self.write(MARGIN + LINE_H, 0, status, "rule")
            self.status = status
        return self.image


class Camera:
    """Frames of one episode from the dataset's video, read forwards."""

    def __init__(self, path, first, count, size, keep=()):
        self.size, self.keep, self.kept = size, set(keep), {}
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
             f"select='between(n,{first},{first + count - 1})',scale={CAM_W}:{CAM_H}", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.index, self.frame = -1, np.zeros((CAM_H, CAM_W, 3), np.uint8)

    def at(self, index):
        while self.index < index:
            data = self.proc.stdout.read(CAM_W * CAM_H * 3)
            if len(data) < CAM_W * CAM_H * 3:
                break
            self.frame = np.frombuffer(data, np.uint8).reshape(CAM_H, CAM_W, 3)
            self.index += 1
            if self.index in self.keep:
                self.kept[self.index] = self.frame
        return self.frame

    def view(self, frame, crop=None):
        """Frame `frame` (one of `keep`, already read), cut to `crop` = [x0, y0, x1, y1] in the
        camera's own pixels."""
        image = self.kept.get(frame, self.frame)
        if crop is None:
            return image
        sx, sy = CAM_W / self.size[0], CAM_H / self.size[1]
        x0, y0, x1, y1 = crop
        return image[int(y0 * sy):max(int(y1 * sy), int(y0 * sy) + 1), int(x0 * sx):max(int(x1 * sx), int(x0 * sx) + 1)]

    def close(self):
        self.proc.stdout.close()
        self.proc.kill()
        self.proc.wait()


def render_episode(job):
    root, episode, out, speed, fps_out, encoder = job
    root = Path(root)
    import pyarrow.dataset as pads

    info = json.loads((root / "meta/info.json").read_text())
    fps = float(info.get("fps", 30))
    cams = [k.removeprefix("observation.images.") for k, v in info["features"].items()
            if k.startswith("observation.images.") and v.get("dtype") == "video"]
    cams = [c for c in cams if not (c.endswith("_right") and c.removesuffix("_right") + "_left" in cams)][:2]
    table = pads.dataset(str(root / "data"), format="parquet").to_table(
        columns=["index", "episode_index", "frame_index", "language_events"]).to_pydict()
    rows = sorted((f, i, ev or []) for i, e, f, ev in zip(table["index"], table["episode_index"],
                                                           table["frame_index"], table["language_events"]) if e == episode)
    first, count = rows[0][1], len(rows)
    record = next(r for r in (json.loads(l) for l in (root / "rollouts.jsonl").read_text().splitlines() if l.strip())
                  if r["episode_index"] == episode)
    task, turns = episode_turns([(f, ev) for f, _, ev in rows])
    font = load_font(FONT_SIZE)
    sizes = {c: tuple(info["features"][f"observation.images.{c}"]["shape"][1::-1]) for c in cams}
    keep = {c: {0} for c in cams}
    readers = {}

    def views(refs, row_frame):
        row = []
        for ref in refs:
            cam, crop = ref.get("camera"), ref.get("crop")
            if cam not in keep:
                continue
            frame = _shown_frame(ref.get("frame"), row_frame)
            keep[cam].add(frame)
            size = sizes[cam] if crop is None else (crop[2] - crop[0], crop[3] - crop[1])
            row.append((cam if crop is None else f"{cam} {list(crop)}",
                        lambda cam=cam, frame=frame, crop=crop: readers[cam].view(frame, crop), size))
        return Views(row, font) if row else None

    chunks, segments, total = build_timeline(turns, record.get("turns") or [], fps, views)
    first_views = [(c, lambda c=c: readers[c].view(0), sizes[c]) for c in cams]
    goal = root / f"goals/episode_{episode:06d}.png"
    if goal.is_file():
        goal = np.asarray(Image.open(goal).convert("RGB"))
        first_views.insert(0, ("goal", lambda: goal, goal.shape[1::-1]))
    chunks.insert(0, ("image", Views(first_views, font), 0.0, 0.0))
    verdict = "SUCCESS" if record.get("task_success") else "FAIL"
    chunks.append(("rule", "-" * 72, total, total))
    chunks.append(("content" if record.get("task_success") else "error",
                   f"{verdict}: episode ended by {record['end']}", total, total))
    height = CAM_H * len(cams)
    panel = Panel(chunks, f"{root.name} · seed {record.get('seed')} · {task}"[:92], height, font)
    for c in cams:
        readers[c] = Camera(root / f"videos/observation.images.{c}/chunk-000/file-000.mp4", first, count, sizes[c], keep[c])
    name = f"{root.name}_seed{record.get('seed')}_{verdict.lower()}.mp4"
    width = CAM_W + PANEL_W
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps_out),
         "-i", "-", *ENCODERS[encoder], "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(Path(out) / name)], stdin=subprocess.PIPE)
    canvas = np.zeros((height, width, 3), np.uint8)
    starts = [s[0] for s in segments]
    turn_starts = [c[2] for c in chunks if c[0] == "rule" and c[1].startswith("-- turn")]
    step, t = speed / fps_out, 0.0
    while t < total + HOLD_S:
        s = max(0, bisect.bisect_right(starts, min(t, total)) - 1)
        t0, t1, f0, f1 = segments[s]
        frame = f1 if t >= t1 or t1 <= t0 else f0 + int((f1 - f0) * (t - t0) / (t1 - t0))
        moving = f1 > f0 and t < t1
        turn = bisect.bisect_right(turn_starts, min(t, total))
        clock = min(t, total)
        state = verdict if t >= total else ("executing" if moving else "generating")
        status = f"turn {turn}/{len(turns)} · {int(clock // 60)}:{int(clock % 60):02d} of " \
                 f"{int(total // 60)}:{int(total % 60):02d} · {speed:g}x · {state}"
        for n, reader in enumerate(readers.values()):
            canvas[n * CAM_H:(n + 1) * CAM_H, :CAM_W] = reader.at(min(frame, count - 1))
        canvas[:, CAM_W:] = panel.render(t, status)
        encoder.stdin.write(canvas.tobytes())
        t += step
    encoder.stdin.close()
    encoder.wait()
    for reader in readers.values():
        reader.close()
    return name, round(total, 1), len(turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--episodes", type=int, nargs="*")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--encoder", choices=sorted(ENCODERS), default="x264")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = []
    for root in args.roots:
        records = [json.loads(l) for l in (Path(root) / "rollouts.jsonl").read_text().splitlines() if l.strip()]
        for record in records:
            if args.episodes is None or record["episode_index"] in args.episodes:
                jobs.append((root, record["episode_index"], args.out, args.speed, args.fps, args.encoder))
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, seconds, turns in pool.map(render_episode, jobs):
            print(f"{name}: {turns} turns, {seconds} s of wall-clock at {args.speed:g}x", flush=True)


if __name__ == "__main__":
    main()
