"""Pad each video that is shorter than its episode with copies of its last frame, so every row
has a frame to decode.

lerobot's streaming encoder used to drop a camera's frame when its queue was full (our fork now
drops the whole row instead). Each lost frame shifted that camera's later frames one row early
and left the episode's last rows with no frame at all, so asking for them fails. Where the
frames went is recorded nowhere, so nothing earlier is moved: the copies go at the end, which
makes every row decodable and leaves every other row exactly as wrong as it was (at the end the
arm is still, so the copies show what the camera saw). Nothing is re-encoded: the existing
frames are stream-copied, and the copies are the episode's last keyframe, repeated.

    python -m thesis.scripts.data.pad_dropped_frames ROOT --out OUT

OUT starts as a hard-linked copy of ROOT; a padded video or a rewritten metadata file replaces
its link, so ROOT is never written to.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import av
import numpy as np
import pandas as pd


def frame_count(path):
    with av.open(str(path)) as c:
        return sum(1 for p in c.demux(video=0) if p.size)


def _copy(packet):
    dup = av.Packet(bytes(packet))
    dup.is_keyframe = True
    return dup


def remux_padded(video, spans, lengths, fps, dst):
    """Stream-copy `video` to `dst`, appending to each episode's span (seconds, [from, to)) as
    many copies of its last keyframe as it is short of its row count. A keyframe decodes on its
    own, so the copies are the camera's own bytes, never re-encoded (with lerobot's keyframe
    every 2 frames it is the episode's last or second-to-last frame). Returns each episode's
    (frames found, copies added)."""
    half = 0.5 / fps
    found, copies = [0] * len(spans), [0] * len(spans)
    with av.open(str(video)) as inp, av.open(str(dst), "w", options={"movflags": "faststart"}) as out:
        src = inp.streams.video[0]
        st = out.add_stream_from_template(template=src, opaque=True)
        st.time_base = src.time_base
        tick = int(round(1 / (fps * src.time_base)))
        n, current, keyframe = 0, 0, None

        def write(packet):
            nonlocal n
            packet.pts = packet.dts = n * tick
            packet.duration = tick
            packet.stream = st
            out.mux(packet)
            n += 1

        def close_episode(i):
            if found[i] > lengths[i]:
                raise SystemExit(f"{video}: episode span {i} has {found[i]} frames for {lengths[i]} rows")
            for _ in range(lengths[i] - found[i]):
                write(_copy(keyframe))
                copies[i] += 1

        for packet in inp.demux(src):
            if packet.dts is None or not packet.size:
                continue
            t = float(packet.pts * src.time_base)
            i = next((i for i, (a, b) in enumerate(spans) if a - half <= t < b - half), None)
            if i is None:
                raise SystemExit(f"{video}: a frame at {t:.3f} s is in no episode's span")
            if i < current:
                raise SystemExit(f"{video}: frames out of order at {t:.3f} s")
            while current < i:
                close_episode(current)
                current += 1
            if packet.is_keyframe:
                keyframe = _copy(packet)
            found[i] += 1
            write(packet)
        while current < len(spans):
            close_episode(current)
            current += 1
    return list(zip(found, copies))


def pad(root, out):
    root, out = Path(root), Path(out)
    shutil.copytree(root, out, copy_function=os.link)
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    metas = {p: pd.read_parquet(p) for p in sorted((out / "meta/episodes").rglob("*.parquet"))}
    rows = [(p, i) for p, m in metas.items() for i in m.index]
    changed, padded = set(), []
    for key in keys:
        col = lambda name: f"videos/{key}/{name}"  # noqa: E731
        files = {}
        for p, i in rows:
            m = metas[p]
            files.setdefault((int(m.at[i, col("chunk_index")]), int(m.at[i, col("file_index")])), []).append((p, i))
        for (chunk, file), members in sorted(files.items()):
            members.sort(key=lambda r: float(metas[r[0]].at[r[1], col("from_timestamp")]))
            video = out / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            lengths = [int(metas[p].at[i, "length"]) for p, i in members]
            if frame_count(video) == sum(lengths):
                continue
            spans = [(float(metas[p].at[i, col("from_timestamp")]), float(metas[p].at[i, col("to_timestamp")])) for p, i in members]
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                joined = Path(tmp) / "joined.mp4"
                counts = remux_padded(video, spans, lengths, fps, joined)
                padded.append((root / video.relative_to(out), video, counts))
                for (frames, added), (p, i) in zip(counts, members, strict=True):
                    if added:
                        print(f"episode {metas[p].at[i, 'episode_index']} {key}: {frames} frames + {added} copies of its last keyframe", flush=True)
                if frame_count(joined) != sum(lengths):
                    raise SystemExit(f"{video}: padded to {frame_count(joined)} frames, not {sum(lengths)}")
                os.replace(joined, video)
            start = 0
            for length, (p, i) in zip(lengths, members, strict=True):
                metas[p].at[i, col("from_timestamp")] = start / fps
                metas[p].at[i, col("to_timestamp")] = (start + length) / fps
                start += length
                changed.add(p)
    for p in changed:
        fresh = p.with_suffix(".tmp")
        metas[p].to_parquet(fresh, index=False)
        os.replace(fresh, p)
    return padded


def compare(padded):
    """Each padded video against its source, decoded side by side: every real frame is the same
    image, and every copy is the image of one of its episode's two last real frames."""
    for source, video, counts in padded:
        with av.open(str(source)) as a, av.open(str(video)) as b:
            old = (f.to_ndarray(format="rgb24") for f in a.decode(video=0))
            new = (f.to_ndarray(format="rgb24") for f in b.decode(video=0))
            for ep, (real, added) in enumerate(counts):
                last = []
                for _ in range(real):
                    x, y = next(old), next(new)
                    if not np.array_equal(x, y):
                        raise SystemExit(f"{video}: a real frame of episode span {ep} changed")
                    last = [*last[-1:], x]
                for _ in range(added):
                    y = next(new).astype(int)
                    if min(np.abs(y - x).mean() for x in last) > 2:
                        raise SystemExit(f"{video}: a copy in episode span {ep} is not its last frame")
            if next(new, None) is not None or next(old, None) is not None:
                raise SystemExit(f"{video}: frame counts differ from what was padded")
    print(f"{len(padded)} padded videos: real frames unchanged, every copy shows its episode's last frame", flush=True)


def check(root):
    """Every video holds one frame per row, and every episode's first and last rows decode."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/padded", root=root)
    for ep in ds.meta.episodes:
        for k in ds.meta.video_keys:
            frames = round((ep[f"videos/{k}/to_timestamp"] - ep[f"videos/{k}/from_timestamp"]) * ds.fps)
            if frames != ep["length"]:
                raise SystemExit(f"episode {ep['episode_index']} {k}: {frames} frames for {ep['length']} rows")
    ends = np.cumsum([int(n) for n in ds.meta.episodes["length"]])
    for end, length in zip(ends, ds.meta.episodes["length"], strict=True):
        for i in (end - length, end - 2, end - 1):
            item = ds[int(i)]
            assert all(item[k].numel() for k in ds.meta.video_keys)
    print(f"all {len(ends)} episodes: one frame per row, first and last rows decode", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    compare(pad(args.root, args.out))
    check(args.out)


if __name__ == "__main__":
    main()
