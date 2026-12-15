"""Agent transcripts: one sample per recorded agent episode, as the chat the model saw.

The harness (experiments/agent/server.py) records each episode as a LeRobot dataset whose
`language_events` column carries the transcript, each row on the frame it landed on: the
system prompt and the first observation's text first, then per model turn an assistant
text row (its text and `reasoning`, when the client logged one), the assistant tool-call
row and the tool row with the result (the one that ran done() carries the model's claim).
The judged outcome is LeRobot's own next.success column on the episode's last frame. Every
image the model got is stored as the exact JPEG it was sent, under views/<hash>.jpg, and the
transcript refers to it by path.

A sample is rebuilt from those rows:

    messages   OpenAI-format chat: system, the first observation's text with its images (the
               goal, then each camera's view), then the turns. An assistant text row
               directly followed by an assistant tool-call row is one model turn, merged
               into one message {reasoning, content, tool_calls}; a text row not followed
               by a call is a text-only turn. Each tool result is the text the client
               showed (output, error, status), its show() views following as a user message
    turns      per assistant turn: its message index, whether it called the tool, and the
               frames before the call ran (s) and after it returned (s')
    tools      the tool schema from meta/info.json
    success    the judged outcome, LeRobot's next.success on the episode's last frame (None when
               the dataset was recorded without a judge)
    claimed    the model's own done(success) claim, from the transcript (None if it never called done)
    player     who played it, as the client recorded it in the first user row: {backend, model,
               weights, identity, run} (runner.run_episode); `weights` is the short id of the
               exact weights (GGUF, mmproj and LoRA content hashes with the LoRA scales), None for
               episodes recorded before it was kept
    weights_changed  True when a `player` row says the weights changed mid-episode

`dataset.weights` (a list of weights ids) keeps only episodes played by those weights, and
always drops episodes whose weights changed mid-episode: the samples an on-policy update uses.

Images are the stored JPEGs as PIL images, the exact pixels the model got. Nothing here tokenizes: the token budget (`max_tokens`) is applied
by whoever holds the tokenizer, with `cut_turns`, which keeps whole turns.
"""

import json
import zlib
from pathlib import Path

import numpy as np

from .base import BaseSource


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


def build_episode(frames, n_frames, stored=None):
    """Messages and turns from one episode's transcript.

    `frames` is [(frame_index, rows)] in frame order, each row a language_events dict.
    `stored(path)` returns an image the harness saved as the model got it (views/<hash>.jpg):
    the first user row ({"text", "images": [{label, path}]}) and each tool row's `shown`
    refer to them by path. None skips images.
    Returns {"messages", "turns", "claimed"}.
    """
    rows = [(int(f), dict(r)) for f, rs in frames for r in (rs or [])]
    last = max(0, int(n_frames) - 1)
    messages, turns, claimed, player, changed = [], [], None, None, False
    i = 0
    while i < len(rows):
        frame, row = rows[i]
        role = row.get("role")
        if role == "system":
            messages.append({"role": "system", "content": row.get("content") or ""})
        elif role == "player":
            changed = changed or "weights_changed" in json.loads(row.get("content") or "{}")
        elif role == "user":
            if player is None and messages and len(messages) == 1:
                player = user_player(row)
            text, refs = user_row(row)
            views = [(ref["label"], stored(ref["path"])) for ref in refs] if stored is not None else []
            messages.append({"role": "user", "content": [{"type": "text", "text": text}, *_image_items(views)]}
                            if views else {"role": "user", "content": text})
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
            result = json.loads(row.get("content") or "{}")
            if isinstance(result.get("done"), dict):
                claimed = bool(result["done"].get("success"))
            messages.append({"role": "tool", "content": tool_result_text(result)})
            if turns and turns[-1]["has_call"]:
                turns[-1].update(frame_after=min(frame, last), think_s=result.get("think_s"),
                                 elapsed_s=result.get("elapsed_s"))
            shown = result.get("shown") or []
            if shown and stored is not None:
                messages.append({"role": "user", "content": _image_items(
                    [(ref["label"], stored(ref["path"])) for ref in shown])})
        i += 1
    return {"messages": messages, "turns": turns, "claimed": claimed, "player": player,
            "weights_changed": changed}


def user_player(row):
    """The `player` the client recorded in the first user row, or None."""
    try:
        parsed = json.loads(row.get("content") or "")
    except json.JSONDecodeError:
        return None
    return parsed.get("player") if isinstance(parsed, dict) else None


def user_row(row):
    """(text, image refs) of a user row: the first observation is recorded as {"text", "images":
    [{label, path}]}; any other user row (a nudge) is plain text, with no images."""
    content = row.get("content") or ""
    if content.startswith("{"):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and "text" in parsed and isinstance(parsed.get("images"), list):
            return str(parsed["text"]), parsed["images"]
    return content, []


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


def _flag(value):
    """A next.done / next.success cell (a bool, or a one-element list of one) as a bool."""
    return bool(value[0] if isinstance(value, list | tuple | np.ndarray) else value)


def episode_outcomes(root):
    """{episode_index: judged success} from a finalized dataset's next.done / next.success,
    or None when it was recorded without a judge. An episode saved without a verdict has no
    done frame and is left out. Raises when the columns break the contract the harness
    writes: at most one done frame per episode, its last, and no success on any other frame."""
    import pyarrow.dataset as pads

    root = Path(root).expanduser()
    info = json.loads((root / "meta" / "info.json").read_text())
    if "next.success" not in info["features"]:
        return None
    t = pads.dataset(str(root / "data"), format="parquet").to_table(
        columns=["episode_index", "frame_index", "next.done", "next.success"]).to_pydict()
    frames = {}
    for ep, fr, done, success in zip(t["episode_index"], t["frame_index"], t["next.done"], t["next.success"]):
        frames.setdefault(int(ep), []).append((int(fr), _flag(done), _flag(success)))
    outcomes = {}
    for ep, rows in sorted(frames.items()):
        rows.sort()
        done = [fr for fr, d, _ in rows if d]
        if done not in ([], [rows[-1][0]]):
            raise ValueError(f"{root} episode {ep}: next.done is set on frames {done}, "
                             f"not only on its last frame {rows[-1][0]}")
        if any(s for _, d, s in rows if not d):
            raise ValueError(f"{root} episode {ep}: next.success is set on a frame that is not done")
        if done:
            outcomes[ep] = rows[-1][2]
    return outcomes


class _Root:
    """One recorded dataset: its transcript rows per episode and their judged outcomes."""

    def __init__(self, root):
        import pyarrow.dataset as pads

        self.root = Path(root).expanduser()
        info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(info.get("fps", 30))
        self.tools = info.get("tools") or []
        table = pads.dataset(str(self.root / "data"), format="parquet").to_table(
            columns=["episode_index", "frame_index", "language_events"]).to_pydict()
        self.episodes = {}
        for ep, fr, ev in zip(table["episode_index"], table["frame_index"], table["language_events"]):
            self.episodes.setdefault(int(ep), []).append((int(fr), ev or []))
        for rows in self.episodes.values():
            rows.sort(key=lambda r: r[0])
        self.outcomes = episode_outcomes(self.root) or {}

    def stored(self, rel):
        from PIL import Image

        with Image.open(self.root / rel) as img:
            return img.convert("RGB")


class AgentTranscriptSource(BaseSource):
    """Agent episodes from a list of recorded datasets (`roots`), one sample per episode."""

    provided_modalities = {"messages", "turns"}

    def __init__(self, cfg, split=None):
        self.cfg = cfg
        roots = cfg.get("roots") or []
        if isinstance(roots, str):
            roots = [roots]
        if not roots:
            raise ValueError("dataset.roots is empty: list the recorded agent datasets to train on")
        self.roots = [_Root(r) for r in roots]
        judged_only = bool(cfg.get("require_outcome", False))
        min_turns = int(cfg.get("min_turns", 1))
        self.index = []
        for r, root in enumerate(self.roots):
            for ep in sorted(root.episodes):
                if judged_only and ep not in root.outcomes:
                    continue
                if not split_keep(f"{root.root}#{ep}", cfg.get("validation_split"), cfg.get("split_seed", 0), split):
                    continue
                self.index.append((r, ep))
        weights = cfg.get("weights")
        if weights is not None:
            keep = {weights} if isinstance(weights, str) else set(weights)

            def played_by(k):
                built = self._build(*k, images=False)
                return not built["weights_changed"] and (built["player"] or {}).get("weights") in keep

            self.index = [k for k in self.index if played_by(k)]
        if min_turns > 1:
            self.index = [k for k in self.index if len(self._build(*k, images=False)["turns"]) >= min_turns]

    def __len__(self):
        return len(self.index)

    def _build(self, r, ep, images=True):
        root = self.roots[r]
        rows = root.episodes[ep]
        built = build_episode(rows, len(rows), stored=root.stored if images else None)
        return {"episode": f"{root.root}#{ep}", "root": str(root.root), "episode_index": ep,
                **built, "tools": root.tools, "fps": root.fps, "frames": len(rows),
                "success": root.outcomes.get(ep), "cut": 0}

    def __getitem__(self, i):
        return self._build(*self.index[i])
