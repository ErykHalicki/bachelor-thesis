"""Run the agent's judge (experiments/agent/judge.py) once on each recorded episode, and write
what it says to a file outside the datasets.

    python -m thesis.scripts.agent_judge ROOT [ROOT ...] --endpoint http://100.102.68.50:8093/v1 --out judged.jsonl

Each ROOT is a dataset recorded by the agent harness; ROOT:3,5 takes only those episodes. The
judge reads the transcript with the images the agent got, and the last recorded frame of each of
the agent's cameras. It is not told the human verdict, which is written beside its judgement.
One JSON line per episode, as it is judged; an episode already in --out without an error is skipped.
"""

import argparse
import io
import json
import re
from pathlib import Path

from thesis.datasets.agent_transcripts import _Root, build_episode
from thesis.experiments.agent.judge import judge_episode
from thesis.experiments.agent.runner import ChatClient


def agent_cameras(messages, features):
    """The cameras whose views the agent's first message has, in its order. A view's label
    starts with its camera's name; a goal's starts with "goal"."""
    names = [k.removeprefix("observation.images.") for k in features if k.startswith("observation.images.")]
    first = next(m for m in messages if m["role"] == "user")["content"]
    labels = [p["text"][1:] for p in first if p["type"] == "text" and p["text"].startswith("[")]
    return [n for label in labels for n in names if re.split(r"[ ,(\]]", label)[0] == n]


def last_frame(root, info, meta, camera, quality=95):
    """A camera's last recorded frame of one episode, as JPEG."""
    import av

    key = f"observation.images.{camera}"
    path = root / info["video_path"].format(video_key=key, chunk_index=int(meta[f"videos/{key}/chunk_index"]),
                                            file_index=int(meta[f"videos/{key}/file_index"]))
    end = float(meta[f"videos/{key}/to_timestamp"]) - 0.5 / info["fps"]
    last = None
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        video.seek(int(max(0.0, end - 1.0) / stream.time_base), stream=stream)
        for frame in video.decode(stream):
            if float(frame.pts * stream.time_base) > end:
                break
            last = frame
    if last is None:
        raise ValueError(f"no frame of {camera} before {end:.2f} s in {path}")
    buf = io.BytesIO()
    last.to_image().save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+")
    p.add_argument("--endpoint", default="http://127.0.0.1:8093/v1")
    p.add_argument("--model", default="qwen4")
    p.add_argument("--out", required=True)
    p.add_argument("--sampling", default='{"temperature": 0.6, "top_p": 0.95, "top_k": 20}')
    p.add_argument("--dump-views", help="also write the final views here, to look at")
    a = p.parse_args(argv)
    import pandas as pd

    chat = ChatClient(a.endpoint, a.model, json.loads(a.sampling))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = [json.loads(line) for line in out.read_text().splitlines()] if out.is_file() else []
    finished = {(r["dataset"], r["episode"]) for r in seen if "error" not in r}
    for spec in a.roots:
        path, _, wanted = spec.partition(":")
        data = _Root(path)
        info = json.loads((data.root / "meta" / "info.json").read_text())
        metas = pd.concat(pd.read_parquet(f) for f in sorted((data.root / "meta" / "episodes").rglob("*.parquet")))
        metas = {int(m["episode_index"]): m for m in metas.to_dict("records")}
        for ep in [int(e) for e in wanted.split(",")] if wanted else sorted(data.episodes):
            if (data.root.name, ep) in finished:
                continue
            rows = data.episodes[ep]
            built = build_episode(rows, len(rows), stored=lambda rel, root=data.root: (root / rel).read_bytes())
            rec = {"dataset": data.root.name, "episode": ep, "human": data.outcomes.get(ep), "claimed": built["claimed"],
                   "player": (built["player"] or {}).get("model"), "calls": sum(t["has_call"] for t in built["turns"])}
            try:
                views = [{"label": c, "jpeg": last_frame(data.root, info, metas[ep], c)}
                         for c in agent_cameras(built["messages"], info["features"])]
                if a.dump_views:
                    folder = Path(a.dump_views)
                    folder.mkdir(parents=True, exist_ok=True)
                    for v in views:
                        (folder / f"{data.root.name}_{ep}_{v['label']}.jpg").write_bytes(v["jpeg"])
                rec.update(judge_episode(chat, built["messages"], views, built["claimed"]))
            except Exception as err:  # noqa: BLE001 - one episode that can't be judged doesn't stop the rest
                rec["error"] = repr(err)[:1000]
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{data.root.name} {ep}: human={rec['human']} claimed={rec['claimed']} calls={rec['calls']} -> "
                  f"{rec.get('verdict') or rec.get('error')} feedback={len(rec.get('feedback') or [])} "
                  f"{ {k: v for k, v in (rec.get('judge') or {}).items() if k.endswith('tokens') or k == 'gen_s'} }", flush=True)


if __name__ == "__main__":
    main()
