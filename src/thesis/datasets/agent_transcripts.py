"""Agent transcripts: one sample per recorded agent episode, as the chat the model saw.

The harness (experiments/agent/server.py) records each episode as a LeRobot dataset whose
`language_events` column carries the transcript, each row on the frame it landed on: the
system prompt and the task first, then per model turn an assistant text row (its text and
`reasoning`, when the client logged one), the assistant tool-call row and the tool row
with the result. `agent_episodes.jsonl` beside the dataset holds each episode's outcome
and the path of its goal image.

A sample is rebuilt from those rows:

    messages   OpenAI-format chat: system, the task with the first observation (goal image,
               then each camera's first frame), then the turns. An assistant text row
               directly followed by an assistant tool-call row is one model turn, merged
               into one message {reasoning, content, tool_calls}; a text row not followed
               by a call is a text-only turn. Each tool result is the text the client
               showed (output, error, status), its show() views following as a user message
    turns      per assistant turn: its message index, whether it called the tool, and the
               frames before the call ran (s) and after it returned (s')
    tools      the tool schema from meta/info.json
    success    the outcome logged in agent_episodes.jsonl (None when unknown)

Images are PIL images downscaled to `show_max_side`; `images: false` drops all of them
(text-only training). Nothing here tokenizes: the token budget (`max_tokens`) is applied
by whoever holds the tokenizer, with `cut_turns`, which keeps whole turns.
"""

import json
import zlib
from pathlib import Path

import numpy as np

from .base import BaseSource

EPISODE_LOG = "agent_episodes.jsonl"


def tool_result_text(result):
    """The text a client shows for one execute_code result, as the MCP client builds it."""
    parts = []
    if result.get("output"):
        parts.append(str(result["output"]))
    if result.get("error"):
        parts.append(f"Error:\n{result['error']}")
    if result.get("status"):
        parts.append(str(result["status"]))
    return "\n".join(parts)


def _image_items(views):
    content = []
    for label, image in views:
        content += [{"type": "text", "text": f"[{label}]"}, {"type": "image", "image": image}]
    return content


def build_episode(frames, n_frames, image=None, goal=None, cameras=(), first_frames=True):
    """Messages and turns from one episode's transcript.

    `frames` is [(frame_index, rows)] in frame order, each row a language_events dict.
    `image(frame, camera, crop)` returns a view as a PIL image (None skips images), `goal`
    the goal image or None. Returns {"messages", "turns"}.
    """
    rows = [(int(f), dict(r)) for f, rs in frames for r in (rs or [])]
    last = max(0, int(n_frames) - 1)
    messages, turns = [], []
    i = 0
    first_user = True
    while i < len(rows):
        frame, row = rows[i]
        role = row.get("role")
        if role == "system":
            messages.append({"role": "system", "content": row.get("content") or ""})
        elif role == "user":
            text = row.get("content") or ""
            if first_user and image is not None:
                views = ([("goal", goal)] if goal is not None else [])
                if first_frames:
                    views += [(cam, image(0, cam, None)) for cam in cameras]
                messages.append({"role": "user", "content": [{"type": "text", "text": text},
                                                             *_image_items(views)]})
            else:
                messages.append({"role": "user", "content": text})
            first_user = False
        elif role == "assistant":
            msg = {"role": "assistant", "reasoning": row.get("reasoning"), "content": row.get("content"),
                   "tool_calls": None}
            calls = row.get("tool_calls")
            if not calls and i + 1 < len(rows):
                nxt = rows[i + 1][1]
                if nxt.get("role") == "assistant" and nxt.get("tool_calls"):
                    i += 1
                    frame, calls = rows[i][0], nxt["tool_calls"]
                    if msg["reasoning"] is None:
                        msg["reasoning"] = nxt.get("reasoning")
            if calls:
                msg["tool_calls"] = [json.loads(c) if isinstance(c, str) else c for c in calls]
            turns.append({"message": len(messages), "has_call": bool(calls),
                          "frame_before": min(frame, last), "frame_after": min(frame, last),
                          "think_s": None, "elapsed_s": None})
            messages.append(msg)
        elif role == "tool":
            try:
                result = json.loads(row.get("content") or "{}")
            except json.JSONDecodeError:
                result = {"output": row.get("content")}
            if not isinstance(result, dict):
                result = {"output": str(result)}
            messages.append({"role": "tool", "content": tool_result_text(result)})
            if turns and turns[-1]["has_call"]:
                turns[-1].update(frame_after=min(frame, last), think_s=result.get("think_s"),
                                 elapsed_s=result.get("elapsed_s"))
            shown = result.get("shown") or []
            if shown and image is not None:
                views = []
                for ref in shown:
                    crop = ref.get("crop")
                    label = ref["camera"] if crop is None else f"{ref['camera']} {list(crop)}"
                    views.append((label, image(_shown_frame(ref.get("frame"), frame), ref["camera"], crop)))
                messages.append({"role": "user", "content": _image_items(views)})
        i += 1
    return {"messages": messages, "turns": turns}


def _shown_frame(ref_frame, row_frame):
    """The frame a show() saw. The harness can log None, or a stale index from an earlier
    episode (one not before the result's own frame); both fall back to frame 0."""
    if ref_frame is None or int(ref_frame) >= int(row_frame):
        return 0
    return int(ref_frame)


def cut_turns(sample, n_turns):
    """`sample` keeping its first `n_turns` assistant turns, each with the results that
    follow it; everything from the next turn on is dropped."""
    turns = sample["turns"]
    if n_turns >= len(turns):
        return sample
    end = turns[n_turns]["message"]
    return {**sample, "messages": sample["messages"][:end], "turns": turns[:n_turns],
            "cut": len(turns) - n_turns}


def split_keep(key, fraction, seed, split):
    """Whether episode `key` is on side `split` of a `fraction` held-out partition."""
    if split is None or not fraction:
        return True
    held = (zlib.crc32(f"{seed}:{key}".encode()) % 10_000) / 10_000 < float(fraction)
    return held if split == "val" else not held


def _downscale(image, max_side):
    from PIL import Image

    w, h = image.size
    if max(w, h) <= max_side:
        return image
    s = max_side / max(w, h)
    return image.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)


class _Root:
    """One recorded dataset: its transcript rows, outcomes and frames."""

    def __init__(self, root, repo_id, cameras):
        import pyarrow.dataset as pads

        self.root = Path(root).expanduser()
        info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(info.get("fps", 30))
        self.tools = info.get("tools") or []
        self.repo_id = repo_id
        all_cams = [k.removeprefix("observation.images.") for k, v in info["features"].items()
                    if k.startswith("observation.images.") and v.get("dtype") in ("video", "image")]
        self.cameras = [c for c in (cameras or all_cams) if c in all_cams]
        table = pads.dataset(str(self.root / "data"), format="parquet").to_table(
            columns=["index", "episode_index", "frame_index", "language_events"]).to_pydict()
        self.episodes = {}
        for idx, ep, fr, ev in zip(table["index"], table["episode_index"], table["frame_index"],
                                   table["language_events"]):
            self.episodes.setdefault(int(ep), []).append((int(fr), int(idx), ev or []))
        for rows in self.episodes.values():
            rows.sort()
        self.outcomes = {}
        log = self.root / EPISODE_LOG
        if log.is_file():
            for line in log.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("saved") and rec.get("episode_index") is not None:
                        self.outcomes[int(rec["episode_index"])] = rec
        self._ds = None

    def frame(self, episode, frame, camera):
        from PIL import Image

        if self._ds is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            self._ds = LeRobotDataset(self.repo_id, root=str(self.root), return_uint8=True)
        index = self.episodes[episode][frame][1]
        pixels = self._ds[index][f"observation.images.{camera}"]
        array = np.asarray(pixels)
        if array.ndim == 3 and array.shape[0] in (1, 3):
            array = array.transpose(1, 2, 0)
        return Image.fromarray(np.ascontiguousarray(array.astype(np.uint8)))

    def goal(self, episode):
        from PIL import Image

        rel = (self.outcomes.get(episode) or {}).get("goal")
        if not rel or not (self.root / rel).is_file():
            return None
        with Image.open(self.root / rel) as img:
            return img.convert("RGB")


class AgentTranscriptSource(BaseSource):
    """Agent episodes from a list of recorded datasets (`roots`), one sample per episode."""

    provided_modalities = {"messages", "turns"}

    def __init__(self, cfg, split=None):
        self.cfg = cfg
        self.images = bool(cfg.get("images", True))
        self.max_side = int(cfg.get("show_max_side", 672))
        self.first_frames = bool(cfg.get("first_frames", True))
        roots = cfg.get("roots") or []
        if isinstance(roots, str):
            roots = [roots]
        if not roots:
            raise ValueError("dataset.roots is empty: list the recorded agent datasets to train on")
        cameras = cfg.get("cameras")
        self.roots = [_Root(r, cfg.get("repo_id") or "local/agent_sessions", cameras) for r in roots]
        only_saved = bool(cfg.get("require_outcome", False))
        min_turns = int(cfg.get("min_turns", 1))
        self.index = []
        for r, root in enumerate(self.roots):
            for ep in sorted(root.episodes):
                if only_saved and ep not in root.outcomes:
                    continue
                if not split_keep(f"{root.root}#{ep}", cfg.get("validation_split"), cfg.get("split_seed", 0), split):
                    continue
                self.index.append((r, ep))
        if min_turns > 1:
            self.index = [k for k in self.index if len(self._build(*k, images=False)["turns"]) >= min_turns]

    def __len__(self):
        return len(self.index)

    def _build(self, r, ep, images):
        root = self.roots[r]
        rows = root.episodes[ep]
        image = goal = None
        if images:
            def image(frame, camera, crop):
                view = root.frame(ep, frame, camera)
                if crop is not None:
                    view = view.crop(tuple(int(c) for c in crop))
                return _downscale(view, self.max_side)

            goal = root.goal(ep)
            goal = None if goal is None else _downscale(goal, self.max_side)
        built = build_episode([(f, ev) for f, _, ev in rows], len(rows), image=image, goal=goal,
                              cameras=root.cameras, first_frames=self.first_frames)
        outcome = root.outcomes.get(ep) or {}
        return {"episode": f"{root.root}#{ep}", "root": str(root.root), "episode_index": ep,
                **built, "tools": root.tools, "fps": root.fps, "frames": len(rows),
                "success": outcome.get("success"), "outcome": outcome, "cut": 0}

    def __getitem__(self, i):
        return self._build(*self.index[i], images=self.images)
