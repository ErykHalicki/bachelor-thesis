"""Give every video of a LeRobot dataset one frame per data row again, after its recorder
dropped frames (a full streaming-encoder queue: "Encoder queue full ... dropped N frame(s)").

A dropped frame is gone, and every later frame of that video sits one row early against the
data. This finds the rows each camera has no frame for and fills each with the frame before
it, so the images line up with the state again. The images that were lost stay lost: a
filled frame is a copy of its neighbour, exact while the scene was still and a short hold
while it moved.

Where: one dynamic program over an episode's rows decides, for every camera at once, which
rows it has no frame for (exactly its N - M of them). It scores each camera's frame-to-frame
change against the joint motion in observation.state (at that camera's latency, found
first), and the two eyes of a stereo pair (zed_left, zed_right: one grab, so they change and
repeat frames together, their raw changes agreeing at 0.999 correlation) against each other,
which pins those down to the frame.
--check deletes known bursts from complete episodes and reports how well they are found.

Each repaired video is re-encoded with the codec settings in meta/info.json, and its
episode's videos/<camera>/to_timestamp in meta/episodes is set to its new length. The dataset
is written to --out; the source is never changed.

    python -m thesis.scripts.data.repair_dropped_frames SRC_ROOT --out DST_ROOT [--workers 2]
    python -m thesis.scripts.data.repair_dropped_frames SRC_ROOT --check
"""

import argparse
import glob
import itertools
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SMALL = (160, 90)
LATENCIES = range(-6, 13)
MOVING_DEG = 0.5
PAIRS = (("observation.images.zed_left", "observation.images.zed_right"),)
PAIR_WEIGHT = 2.0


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


def features(e):
    """Per frame: (A, R). A in [0, 1] is how much it changed from the frame before, past the
    camera's noise, for matching the joint motion; R is that change as it is, over the
    camera's typical change, for matching the other eye of a stereo pair: the two eyes share
    one grab, so their changes (noise and repeated frames included) agree frame by frame."""
    e = np.asarray(e, float)
    lo, hi = np.percentile(e, 50), np.percentile(e, 99)
    a = np.clip((e - lo) / max(hi - lo, 1e-6), 0, 1)
    typical = np.median(e[e > 0]) if (e > 0).any() else 1.0
    return np.concatenate([[0.0], a]), np.concatenate([[0.0], e / typical])


def state_motion(s, n):
    """Per row t, in [0, 1]: joint motion from row t - 1 to t (0 for row 0)."""
    return np.concatenate([[0.0], np.clip(np.asarray(s, float) / MOVING_DEG, 0, 1)])[:n]


def latency(a, b, moving_rows=300):
    """The lag in rows at which a camera's change best follows the joint motion: its frame for
    row t shows the arm as it was at row t - lag. Each dropped frame shifts every later frame
    by one more row, so it is fit on the episode's opening (until ~moving_rows rows of motion),
    before most drops."""
    end = int(np.searchsorted(np.cumsum(b > 0.2), moving_rows)) + 50
    a, b = a[:end], b[:end]
    best = None
    for lat in LATENCIES:
        x, y = (a[lat:], b[:len(b) - lat]) if lat >= 0 else (a[:len(a) + lat], b[-lat:])
        n = min(len(x), len(y))
        r = float(np.corrcoef(x[:n], y[:n])[0, 1]) if n > 10 else -1.0
        if best is None or r > best[0]:
            best = (r, lat)
    return best[1]


def align(feats, b, missing):
    """Which rows each camera has no frame for. feats: {cam: (A, Z)} per present frame; b: the
    state motion per row; missing: {cam: rows without a frame}. Returns {cam: sorted rows}."""
    cams = list(feats)
    n = len(b)
    lats = {c: latency(feats[c][0], b) for c in cams}
    for p, q in PAIRS:
        if p in lats and q in lats:
            lats[q] = lats[p]
    dims = tuple(missing[c] + 1 for c in cams)
    grid = np.indices(dims)
    masks = list(itertools.product((0, 1), repeat=len(cams)))
    pairs = [(cams.index(p), cams.index(q)) for p, q in PAIRS if p in cams and q in cams]
    score = np.full(dims, -np.inf)
    score[(0,) * len(cams)] = 0.0
    back = np.zeros((n,) + dims, np.uint8)
    for t in range(n):
        best = np.full(dims, -np.inf)
        for m_i, mask in enumerate(masks):
            prev = score
            for k, m in enumerate(mask):
                if m:
                    prev = np.concatenate([np.full(prev.shape[:k] + (1,) + prev.shape[k + 1:], -np.inf),
                                           np.take(prev, range(prev.shape[k] - 1), axis=k)], axis=k)
            if not np.isfinite(prev).any():
                continue
            term = np.zeros(dims)
            idx = {}
            for k, c in enumerate(cams):
                if mask[k]:
                    continue
                i = t - grid[k]
                ok = (i >= 0) & (i < len(feats[c][0]))
                i = np.clip(i, 0, len(feats[c][0]) - 1)
                idx[k] = i
                bt = b[min(max(t - lats[c], 0), n - 1)]
                term = np.where(ok, term - (feats[c][0][i] - bt) ** 2, -np.inf)
            for p, q in pairs:
                if p in idx and q in idx:
                    rp, rq = feats[cams[p]][1][idx[p]], feats[cams[q]][1][idx[q]]
                    term = term - PAIR_WEIGHT * np.abs(rp - rq)
            cand = prev + term
            better = cand > best
            best = np.where(better, cand, best)
            back[t][better] = m_i
        score = best
    state = tuple(missing[c] for c in cams)
    if not np.isfinite(score[state]):
        raise RuntimeError("no alignment uses every camera's missing count")
    rows = {c: [] for c in cams}
    for t in range(n - 1, -1, -1):
        mask = masks[back[t][state]]
        for k, m in enumerate(mask):
            if m:
                rows[cams[k]].append(t)
        state = tuple(sv - m for sv, m in zip(state, mask))
    return {c: sorted(r) for c, r in rows.items()}, lats


def rewrite(src, dst, gone, n_rows, info, fps):
    """Re-encode src to dst with one frame per row: each row in `gone` gets the frame before it
    (the first frame, for rows before any)."""
    import av

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{info['video.width']}x{info['video.height']}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", str(info.get("video.preset") or "ultrafast"),
           "-crf", str(info.get("video.crf") or 30), "-g", str(info.get("video.g") or 2),
           "-pix_fmt", str(info.get("video.pix_fmt") or "yuv420p"), "-an", str(dst)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert enc.stdin is not None
    gone, written, prev = set(gone), 0, None
    with av.open(str(src)) as box:
        frames = (f.to_ndarray(format="rgb24").tobytes() for f in box.decode(video=0))
        nxt = next(frames)
        for t in range(n_rows):
            if t in gone:
                enc.stdin.write(prev if prev is not None else nxt)
            else:
                prev = nxt
                enc.stdin.write(prev)
                nxt = next(frames, None)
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


def episode_signals(root, info, ep, keys):
    state = episode_rows(root, info, ep)
    b = state_motion(joint_motion(state, info["features"]["observation.state"]["names"]), len(state))
    motion = {k: image_motion(video_path(root, info, ep, k)) for k in keys}
    return b, motion


def repair_episode(job):
    root, out, info, ep, keys = job
    n = int(ep["length"])
    b, motion = episode_signals(root, info, ep, keys)
    missing = {k: n - (len(e) + 1) for k, e in motion.items()}
    if any(v < 0 for v in missing.values()):
        raise RuntimeError(f"episode {int(ep['episode_index'])}: more frames than rows {missing}")
    todo = [k for k in keys if missing[k]]
    if not todo:
        return int(ep["episode_index"]), {}, {}
    feats = {k: features(motion[k]) for k in keys}
    rows, lats = align(feats, b, missing)
    for k in todo:
        rewrite(video_path(root, info, ep, k), video_path(out, info, ep, k), rows[k], n, info["features"][k]["info"], info["fps"])
    return int(ep["episode_index"]), {k: rows[k] for k in todo}, lats


def episodes_meta(root):
    files = sorted(glob.glob(str(Path(root) / "meta/episodes/*/*.parquet")))
    return files, pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def video_keys(info):
    return [k for k, v in info["features"].items() if v.get("dtype") == "video"]


def bursts(rows):
    """[(first row, length)] of runs of consecutive rows."""
    out = []
    for r in rows:
        if out and r == out[-1][0] + out[-1][1]:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((r, 1))
    return out


def repair(root, out, workers):
    root, out = Path(root), Path(out)
    info = json.loads((root / "meta/info.json").read_text())
    keys = video_keys(info)
    if out.exists():
        raise SystemExit(f"{out} exists")
    shutil.copytree(root, out)
    files, meta = episodes_meta(root)
    fixed = set()
    with ProcessPoolExecutor(workers) as pool:
        for ep, rows, lats in pool.map(repair_episode, [(root, out, info, ep, keys) for _, ep in meta.iterrows()]):
            if not rows:
                print(f"episode {ep}: complete", flush=True)
            for k, r in rows.items():
                fixed.add((ep, k))
                print(f"episode {ep} {k}: {len(r)} filled, latency {lats[k]}, at (row, count) {bursts(r)}", flush=True)
    for f in files:
        df = pd.read_parquet(f)
        for i, row in df.iterrows():
            for key in keys:
                if (int(row["episode_index"]), key) in fixed:
                    df.at[i, f"videos/{key}/to_timestamp"] = row[f"videos/{key}/from_timestamp"] + int(row["length"]) / info["fps"]
        df.to_parquet(Path(out) / Path(f).relative_to(root))
    print(f"repaired {len(fixed)} videos into {out}")


def check(root, cut=None, seed=0):
    """Delete known bursts from each camera of every complete episode and report how many rows
    end up with the wrong frame."""
    info = json.loads((Path(root) / "meta/info.json").read_text())
    keys = video_keys(info)
    cut = cut or {"observation.images.zed_left": (12, 6, 3), "observation.images.zed_right": (5, 3),
                  "observation.images.wrist_cam": (3, 1)}
    _, meta = episodes_meta(root)
    rng = np.random.default_rng(seed)
    for _, ep in meta.iterrows():
        n = int(ep["length"])
        b, motion = episode_signals(root, info, ep, keys)
        if any(len(e) + 1 != n for e in motion.values()):
            continue
        feats, missing, truth = {}, {}, {}
        for k in keys:
            keep = np.ones(n, bool)
            for size in cut.get(k, ()):
                at = int(rng.integers(n // 10, n - n // 10))
                keep[at:at + size] = False
            kept = np.flatnonzero(keep)
            # across a gap, the change is taken as the sum of the changes it spans
            e_cut = np.diff(np.cumsum(np.concatenate([[0.0], motion[k]]))[kept])
            feats[k], missing[k], truth[k] = features(e_cut), n - len(kept), np.flatnonzero(~keep)
        rows, lats = align(feats, b, missing)
        for k in keys:
            est = np.zeros(n, int)
            est[rows[k]] = 1
            tru = np.zeros(n, int)
            tru[truth[k]] = 1
            wrong = np.cumsum(est) != np.cumsum(tru)
            print(f"episode {int(ep['episode_index'])} {k.split('.')[-1]}: cut {bursts(list(truth[k]))}, found {bursts(rows[k])}, "
                  f"latency {lats[k]}; rows with the wrong frame {int(wrong.sum())} ({int((wrong & (b > 0)).sum())} while moving)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("root", help="the dataset's directory")
    p.add_argument("--out", help="where to write the repaired dataset")
    p.add_argument("--workers", type=int, default=2)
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
