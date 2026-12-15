"""Render recorded agent episodes as videos with the model's output streamed beside the cameras.

    python -m thesis.scripts.agent_video OUT_DIR ROOT [ROOT ...] [--speed 2] [--episodes 0 4] [--jobs 8] [--encoder x264|nvenc|videotoolbox]

Each ROOT is a dataset recorded by the harness; everything comes from it (the transcript, the
images the model got under views/, the judged outcome in next.success). One mp4 per episode: two cameras stacked on the left (the first two recorded, skipping
the right image of a stereo pair), a text panel on the right. The
timeline is the episode's: the cameras play the frames (holding for the logged think_s where
thinking was not recorded), the reasoning, reply and code are written out while the model
thinks, and each tool result is printed on the frame it came back. The top of the text panel stays put: the task
and the goal images. The other images the model was given sit in the text where it got them:
the first camera views at the top, and every show()n image under its call's result. Needs ffmpeg on PATH.
"""

import argparse
import bisect
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from thesis.datasets.agent_transcripts import episode_outcomes, user_row
from thesis.utils.agent_view import (
    CAM_H,
    CAM_W,
    FONT_SIZE,
    GOAL_ROWS,
    LINE_H,
    MARGIN,
    PANEL_W,
    TASK_LINES,
    Glyphs,
    Views,
    call_code,
    load_font,
    parse_result,
    result_chunks,
    split_reasoning,
)

HOLD_S = 6.0
ENCODERS = {"x264": ["-c:v", "libx264", "-crf", "26", "-preset", "veryfast"],
            "nvenc": ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "30", "-b:v", "0"],
            "videotoolbox": ["-c:v", "h264_videotoolbox", "-b:v", "1500k"]}


def stored_view(root, ref):
    """(label, loader, size) of an image the harness saved as the model got it."""
    with Image.open(root / ref["path"]) as img:
        pixels = np.asarray(img.convert("RGB"))
    return ref["label"], lambda: pixels, pixels.shape[1::-1]


def episode_task(root, task_index):
    """The episode's task (the harness records the directive as it) from meta/tasks.parquet."""
    import pandas as pd

    frame = pd.read_parquet(root / "meta/tasks.parquet")
    return next(str(t) for t, i in zip(frame.index, frame["task_index"]) if int(i) == int(task_index))


def episode_videos(root, info, episode, cams, fps):
    """{camera: (mp4 path, the episode's first frame in it)}, from meta/episodes: a dataset may
    keep each episode in its own file, or several in one."""
    import pyarrow.dataset as pads

    keys = [f"videos/observation.images.{c}/{k}" for c in cams for k in ("chunk_index", "file_index", "from_timestamp")]
    rows = pads.dataset(str(root / "meta/episodes"), format="parquet").to_table(columns=["episode_index", *keys])
    row = next(r for r in rows.to_pylist() if r["episode_index"] == episode)
    out = {}
    for c in cams:
        key = f"observation.images.{c}"
        path = root / info["video_path"].format(video_key=key, chunk_index=row[f"videos/{key}/chunk_index"],
                                                file_index=row[f"videos/{key}/file_index"])
        out[c] = (path, round(row[f"videos/{key}/from_timestamp"] * fps))
    return out


def episode_turns(rows):
    """[(frame of the reply, reasoning, content, code, frame of the result, result content)]"""
    events = [(frame, ev) for frame, evs in rows for ev in evs]
    turns, i = [], 0
    while i < len(events):
        frame, ev = events[i]
        role = ev.get("role")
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
    return turns


def build_timeline(turns, fps, count, views):
    """Text chunks (style, text, t0, t1) and segments (t0, t1, frame0, frame1, executing). A
    turn's thinking plays the frames from the previous result to its call; recorded without
    thinking frames (record_thinking off), the camera holds for the turn's think_s instead
    (150 characters a second without one). The reasoning, reply and code are written out over
    it, the call's frames play, and the result is printed on the frame it came back.
    `views(refs)` is the image row for a result's `shown` list, or None."""
    chunks, segments, t, last = [], [], 0.0, 0
    for n, turn in enumerate(turns):
        streamed = [(s, turn[k]) for s, k in (("reasoning", "reasoning"), ("content", "content"), ("code", "code"))
                    if turn[k]]
        chars = sum(len(text) for _, text in streamed)
        gap = turn["frame"] - last
        think = gap / fps if gap > 0 else float((turn["result"] or {}).get("think_s") or chars / 150.0)
        chunks.append(("rule", f"-- turn {n + 1} " + "-" * 60, t, t))
        segments.append((t, t + think, last, turn["frame"], False))
        at = t
        for style, text in streamed:
            span = think * len(text) / max(chars, 1)
            if style == "code":
                chunks.append(("rule", "> execute_code", at, at))
            chunks.append((style, text, at, at + span))
            at += span
        t += think
        last = turn["frame"]
        if turn["result"] is not None:
            moved = (turn["result_frame"] - turn["frame"]) / fps
            segments.append((t, t + moved, turn["frame"], turn["result_frame"], True))
            t += moved
            last = turn["result_frame"]
            for style, text in result_chunks(turn["result"]):
                chunks.append((style, text, t, t))
            row = views(turn["result"].get("shown") or [])
            if row is not None:
                chunks.append(("image", row, t, t))
    tail = (count - 1 - last) / fps
    segments.append((t, t + tail, last, count - 1, False))
    return chunks, segments, t + tail


class Panel:
    """The text panel, drawn one character at a time from a cache of glyphs. Its top stays put:
    the title, the status line, the task (cut to TASK_LINES) and the goal images (`goals`, a
    Views row, or None); the transcript scrolls beneath them."""

    def __init__(self, chunks, title, task, goals, height, font):
        self.text = Glyphs(font)
        self.image = np.zeros((height, PANEL_W, 3), np.uint8)
        self.write(MARGIN, 0, title, "task")
        y = MARGIN + 2 * LINE_H
        lines = self.text.wrap(f"task: {task}")
        if len(lines) > TASK_LINES:
            lines = lines[:TASK_LINES - 1] + [(lines[TASK_LINES - 1][0][:-1] + "…", 0)]
        for piece, _ in lines:
            self.write(y, 0, piece, "task")
            y += LINE_H
        for k in range(goals.rows if goals is not None else 0):
            strip = goals.strip(k)
            self.image[y:y + LINE_H, MARGIN:MARGIN + strip.shape[1]] = strip
            y += LINE_H
        self.write(y, 0, "=" * self.text.columns, "rule")
        self.top = y + LINE_H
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
        self.line, self.column, self.row, self.status = 0, 0, 0, None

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

    def __init__(self, path, first, count):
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
        return self.frame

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
        columns=["index", "episode_index", "frame_index", "task_index", "language_events"]).to_pydict()
    rows = sorted((f, i, ev or []) for i, e, f, ev in zip(table["index"], table["episode_index"],
                                                           table["frame_index"], table["language_events"]) if e == episode)
    first, count = rows[0][1], len(rows)
    task_index = table["task_index"][table["index"].index(first)]
    outcome = (episode_outcomes(root) or {}).get(episode)
    turns = episode_turns([(f, ev) for f, _, ev in rows])
    claimed = next((t["result"]["done"].get("success") for t in turns
                    if t["result"] and isinstance(t["result"].get("done"), dict)), None)
    font = load_font(FONT_SIZE)

    def views(refs):
        return Views([stored_view(root, ref) for ref in refs], font) if refs else None

    chunks, segments, total = build_timeline(turns, fps, count, views)
    opening, images = user_row(next(ev for _, _, evs in rows for ev in evs if ev.get("role") == "user"))
    goals = [ref for ref in images if ref["label"].startswith("goal ")]
    cameras = [ref for ref in images if ref not in goals]
    chunks[:0] = [("content", opening, 0.0, 0.0), *([("image", views(cameras), 0.0, 0.0)] if cameras else [])]
    verdict = "UNJUDGED" if outcome is None else ("SUCCESS" if outcome else "FAIL")
    ending = "ended without done()" if claimed is None else f"the model called done({claimed})"
    chunks.append(("rule", "-" * 72, total, total))
    chunks.append(("content" if outcome else "error", f"{verdict}: {ending}", total, total))
    height = CAM_H * len(cams)
    pinned = Views([stored_view(root, ref) for ref in goals], font, GOAL_ROWS) if goals else None
    panel = Panel(chunks, f"{root.name} · episode {episode}"[:92], episode_task(root, task_index), pinned, height, font)
    readers = {c: Camera(path, start, count) for c, (path, start) in episode_videos(root, info, episode, cams, fps).items()}
    name = f"{root.name}_ep{episode:04d}_{verdict.lower()}.mp4"
    width = CAM_W + PANEL_W
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps_out),
         "-i", "-", *ENCODERS[encoder], "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(Path(out) / name)], stdin=subprocess.PIPE)
    canvas = np.zeros((height, width, 3), np.uint8)
    starts = [seg[0] for seg in segments]
    turn_starts = [c[2] for c in chunks if c[0] == "rule" and c[1].startswith("-- turn")]
    step, t = speed / fps_out, 0.0
    while t < total + HOLD_S:
        t0, t1, f0, f1, executing = segments[max(0, bisect.bisect_right(starts, min(t, total)) - 1)]
        frame = f1 if t >= t1 or t1 <= t0 else f0 + int((f1 - f0) * (t - t0) / (t1 - t0))
        moving = executing and t < t1
        turn = bisect.bisect_right(turn_starts, min(t, total))
        clock = min(t, total)
        state = verdict if t >= total else ("executing" if moving else "thinking")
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
    import pyarrow.dataset as pads

    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = []
    for root in args.roots:
        episodes = sorted(set(pads.dataset(str(Path(root) / "data"), format="parquet")
                              .to_table(columns=["episode_index"]).column("episode_index").to_pylist()))
        for episode in episodes:
            if args.episodes is None or episode in args.episodes:
                jobs.append((root, episode, args.out, args.speed, args.fps, args.encoder))
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, seconds, turns in pool.map(render_episode, jobs):
            print(f"{name}: {turns} turns, {seconds} s of wall-clock at {args.speed:g}x", flush=True)


if __name__ == "__main__":
    main()
