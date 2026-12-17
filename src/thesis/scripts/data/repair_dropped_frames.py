"""Give every video of a LeRobot dataset one frame per data row again, after its recorder
dropped frames (a full streaming-encoder queue: "Encoder queue full ... dropped N frame(s)").

A dropped frame is gone, and every later frame of that video sits one row early against the
data. This finds where each camera's frames went missing and fills each gap with the frame
before it, so the images line up with the state again. The images that were lost stay lost:
a filled frame is a copy of its neighbour, exact while the scene was still and a short hold
while it moved.

Where: the per-frame image change (the camera sees the arm move) is matched against the joint
motion in observation.state. A dynamic program places the N - M missing frames (N rows, M
video frames) to maximise that match, with a penalty per gap so the few bursts a stalled
encoder causes win over scattered single drops, and a constant camera latency searched first.
--check deletes known bursts from a complete video and reports how well they are found.

Each video is re-encoded with the codec settings in meta/info.json, and each episode's
videos/<camera>/to_timestamp in meta/episodes is set to its new length. The dataset is
written to --out; the source is never changed.

    python -m thesis.scripts.data.repair_dropped_frames SRC_ROOT --out DST_ROOT [--workers 6]
    python -m thesis.scripts.data.repair_dropped_frames SRC_ROOT --check
"""

import argparse
import glob
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SMALL = (160, 90)
LATENCIES = range(-6, 13)
GAP_PENALTY = 3.0


def standardise(x):
    x = np.log(np.asarray(x, float) + 1e-3)
    return (x - x.mean()) / (x.std() + 1e-9)


def image_motion(path):
    """Mean absolute change between consecutive frames, on small greyscale copies: M - 1 values."""
    import av

    out, prev = [], None
    with av.open(str(path)) as box:
        for frame in box.decode(video=0):
            g = frame.to_ndarray(format="gray", width=SMALL[0], height=SMALL[1]).astype(np.float32)
            if prev is not None:
                out.append(float(np.abs(g - prev).mean()))
            prev = g
    return np.array(out)


def joint_motion(state, names):
    """Joint-position change between consecutive rows (deg, summed over joints): N - 1 values."""
    pos = [i for i, n in enumerate(names) if n.endswith(".pos")]
    q = np.asarray(state)[:, pos]
    return np.abs(np.diff(q, axis=0)).sum(1)


def place(e, s, d, penalty=GAP_PENALTY):
    """Where d missing frames went: c[j] = frames missing before video frame j (0..d, never
    falling), and the camera latency. Video frame j then belongs to row j + c[j]. The change
    between video frames j and j+1 is scored against all the joint motion between their rows,
    so a gap mid-motion (one large jump in the image) fits only where it happened."""
    a = standardise(e)
    log_s = np.log(np.asarray(s, float) + 1e-3)
    mu, sd = log_s.mean(), log_s.std() + 1e-9
    cum = np.concatenate([[0.0], np.cumsum(s)])
    cs = np.arange(d + 1)
    later = cs[None, :] >= cs[:, None]
    cost = np.where(cs[None, :] == cs[:, None], 0.0, penalty)
    best = None
    for lat in LATENCIES:
        score, back = np.zeros(d + 1), np.zeros((len(a), d + 1), np.int16)
        for j in range(len(a)):
            r0 = np.clip(j + cs - lat, 0, len(s))
            r1 = np.clip(j + 1 + cs - lat, 0, len(s))
            span = np.maximum(cum[r1][None, :] - cum[r0][:, None], 0.0)
            match = a[j] * (np.log(span + 1e-3) - mu) / sd
            cand = np.where(later, score[:, None] + match - cost, -np.inf)
            back[j] = np.argmax(cand, axis=0)
            score = cand[back[j], cs]
        end = int(np.argmax(score))
        if best is None or score[end] > best[0]:
            best = (score[end], lat, end, back)
    _, lat, c, back = best
    path = np.zeros(len(a) + 1, int)
    path[len(a)] = c
    for j in range(len(a) - 1, -1, -1):
        c = int(back[j, c])
        path[j] = c
    return path, lat


def rewrite(src, dst, c, n_rows, info, fps):
    """Re-encode src to dst with frame j preceded by c[j] - c[j-1] copies of frame j-1 (copies
    of frame 0 before it for c[0], of the last after it for the rest), n_rows frames in all."""
    import av

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{info['video.width']}x{info['video.height']}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", str(info.get("video.preset") or "ultrafast"),
           "-crf", str(info.get("video.crf") or 30), "-g", str(info.get("video.g") or 2),
           "-pix_fmt", str(info.get("video.pix_fmt") or "yuv420p"), "-an", str(dst)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    written, prev = 0, None
    with av.open(str(src)) as box:
        for j, frame in enumerate(box.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24").tobytes()
            fill = int(c[j]) - (int(c[j - 1]) if j else 0)
            for _ in range(fill):
                enc.stdin.write(prev if prev is not None else rgb)
                written += 1
            enc.stdin.write(rgb)
            written += 1
            prev = rgb
    for _ in range(n_rows - written):
        enc.stdin.write(prev)
        written += 1
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {src}")
    return written


def episode_rows(root, info, ep):
    path = Path(root) / info["data_path"].format(chunk_index=int(ep["data/chunk_index"]), file_index=int(ep["data/file_index"]))
    df = pd.read_parquet(path, columns=["episode_index", "observation.state"])
    df = df[df.episode_index == int(ep["episode_index"])]
    return np.stack(df["observation.state"].to_numpy())


def video_path(root, info, ep, key):
    return Path(root) / info["video_path"].format(video_key=key, chunk_index=int(ep[f"videos/{key}/chunk_index"]),
                                                  file_index=int(ep[f"videos/{key}/file_index"]))


def repair_one(job):
    root, out, info, ep, key = job
    fps = info["fps"]
    src, dst = video_path(root, info, ep, key), video_path(out, info, ep, key)
    n = int(ep["length"])
    state = episode_rows(root, info, ep)
    e = image_motion(src)
    m = len(e) + 1
    d = n - m
    if d < 0:
        raise RuntimeError(f"{src}: {m} frames for {n} rows")
    if d == 0:
        return int(ep["episode_index"]), key, 0, None, []
    c, lat = place(e, joint_motion(state, info["features"]["observation.state"]["names"]), d)
    gaps = [(int(j), int(c[j] - (c[j - 1] if j else 0))) for j in range(m) if c[j] != (c[j - 1] if j else 0)]
    if c[-1] < d:
        gaps.append((m, int(d - c[-1])))
    rewrite(src, dst, c, n, info["features"][key]["info"], fps)
    return int(ep["episode_index"]), key, d, lat, gaps


def episodes_meta(root):
    files = sorted(glob.glob(str(Path(root) / "meta/episodes/*/*.parquet")))
    return files, pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def repair(root, out, workers):
    root, out = Path(root), Path(out)
    info = json.loads((root / "meta/info.json").read_text())
    keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    if out.exists():
        raise SystemExit(f"{out} exists")
    shutil.copytree(root, out)
    files, meta = episodes_meta(root)
    jobs = [(root, out, info, ep, key) for _, ep in meta.iterrows() for key in keys]
    fixed = {}
    with ProcessPoolExecutor(workers) as pool:
        for ep, key, d, lat, gaps in pool.map(repair_one, jobs):
            print(f"episode {ep} {key}: {d} missing" + (f", latency {lat}, filled at (frame, count) {gaps}" if d else ""), flush=True)
            if d:
                fixed[(ep, key)] = True
    for f in files:
        df = pd.read_parquet(f)
        for i, row in df.iterrows():
            for key in keys:
                if (int(row["episode_index"]), key) in fixed:
                    df.at[i, f"videos/{key}/to_timestamp"] = row[f"videos/{key}/from_timestamp"] + int(row["length"]) / info["fps"]
        df.to_parquet(Path(out) / Path(f).relative_to(root))
    print(f"repaired {len(fixed)} videos into {out}")


def check(root, bursts=((0.2, 6), (0.45, 1), (0.7, 14)), seed=0):
    """Delete known bursts from every complete video and report how far off the placement is."""
    info = json.loads((Path(root) / "meta/info.json").read_text())
    keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    _, meta = episodes_meta(root)
    rng = np.random.default_rng(seed)
    for _, ep in meta.iterrows():
        state = episode_rows(root, info, ep)
        s = joint_motion(state, info["features"]["observation.state"]["names"])
        for key in keys:
            e = image_motion(video_path(root, info, ep, key))
            if len(e) + 1 != int(ep["length"]):
                continue
            m = len(e) + 1
            keep = np.ones(m, bool)
            for frac, size in bursts:
                at = int(m * (frac + rng.uniform(-0.05, 0.05)))
                keep[at:at + size] = False
            kept = np.flatnonzero(keep)
            true_c = kept - np.arange(len(kept))
            # across a gap, the change is taken as the sum of the changes it spans
            e_cut = np.diff(np.cumsum(np.concatenate([[0.0], e]))[kept])
            c, lat = place(e_cut, s, m - len(kept))
            off = np.abs(c - true_c)
            moving = s[np.clip(kept, 0, len(s) - 1)] > 0.5
            print(f"episode {int(ep['episode_index'])} {key}: {m - len(kept)} deleted in {len(bursts)} bursts; latency {lat}; "
                  f"frames misplaced {int((off > 0).sum())} of {len(kept)} ({int(((off > 0) & moving).sum())} while the arm moved), "
                  f"worst {int(off.max())}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("root", help="the dataset's directory")
    p.add_argument("--out", help="where to write the repaired dataset")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true", help="test the placement on videos that dropped nothing")
    a = p.parse_args()
    if a.check:
        check(a.root)
    elif a.out:
        repair(a.root, a.out, a.workers)
    else:
        p.error("give --out or --check")


if __name__ == "__main__":
    main()
