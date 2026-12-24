"""Videos of a goal-conditioned value watching held-out episodes of a mixture dataset.

On top, the cameras the model sees at the current step and the goal, which is the episode's
own final frame. Below, V(s_t, g) over the episode with a dot at the current step. The
dashed line is what a perfect estimate of the time actually left would read,
gamma ** (steps left). One video per episode, at the dataset's step rate.

Episodes are drawn at random: `--episodes` members of the checkpoint's mixture (or of
`--members`, for a length only some of them reach), then one held-out episode of each
between `--min-steps` and `--max-steps` long.

`rollout` watches one recorded agent episode instead (a LeRobot dataset of the agent
harness), toward the goal images the agent was given. It keeps only the frames where the arm
moves while a call runs, so the time the model spends thinking is cut out, along with the
calls that only look. The dashed line counts those kept steps to the end of the episode.

A robot outside the checkpoint's mixture has no trained state layer (`encoders.proprio` has
one per embodiment), so `rollout` masks the proprio token out of attention. `values
--no-proprio` does the same to held-out episodes, which shows what the mask alone costs.

It runs as two passes so each fits a small Slurm job beside a training run. `values` needs
a GPU: it builds the model there, reads the episodes and writes `watched.pkl`. `render`
needs none: it draws the videos from that file.

    python -m thesis.debug.value_video values <checkpoint.pt> <out dir> --seed 0
    python -m thesis.debug.value_video rollout <checkpoint.pt> <dataset root> <out dir> --episode 3
    python -m thesis.debug.value_video render <out dir>

The plot is erykstyle, from ~/projects/paper-figures.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGES = "observation.images"
WATCHED = "watched.pkl"
PROPRIO_VALID = "proprio_valid"


def _jpeg(chw):
    rgb = chw.permute(1, 2, 0).numpy()
    return cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]


def _unjpeg(buf):
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


def load_model(path, proprio=True):
    """(model, config, step) of a checkpoint, built on the GPU. Without `proprio`, the state's
    proprio token is masked out of attention. The checkpoint holds the
    frozen backbone too, so no pretrained weights are fetched, and its tensors are read
    memory-mapped, so the host never holds a copy of the model."""
    import torch
    from omegaconf import OmegaConf

    from thesis.algorithms import build_algorithm

    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = OmegaConf.create(ckpt["config_yaml"])
    for name, spec in cfg.algorithm.encoders.items():
        if spec.get("frozen"):
            OmegaConf.update(cfg, f"algorithm.encoders.{name}.weights", "checkpoint", force_add=True)
    if not proprio:
        OmegaConf.update(cfg, "algorithm.conditioning.state.parts.proprio.valid", {"views": PROPRIO_VALID},
                         force_add=True)
    with torch.device("cuda"):
        model = build_algorithm(cfg.algorithm)
    model = model.cuda()
    model.load_state_dict(ckpt["model"])
    model.norm_stats, model.norm_method = ckpt.get("norm_stats"), ckpt.get("norm_method")
    return model.eval(), cfg, int(ckpt["step"])


def pick_episode(member, rng, min_steps, max_steps):
    """(episode, last step) of a random episode of the member's split within the length
    bounds."""
    for o in rng.permutation(len(member.episodes)):
        episode = int(member.episodes[o])
        last = member.last_step(int(member.source.lengths[episode]) - 1)
        if min_steps <= last + 1 <= max_steps:
            return episode, last
    raise ValueError(f"{member.embodiment.name}: no held-out episode of {min_steps} to "
                     f"{max_steps} steps")


def predict(model, stream, items):
    """(V, rows to the goal) of a list of dataset items, as arrays."""
    import torch

    batch = {k: torch.stack([item[k] for item in items]).cuda() for k in items[0]}
    # read only by a model loaded without proprio
    batch[PROPRIO_VALID] = torch.zeros(len(items), 1, dtype=torch.bool, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        v = model.linked(stream, model.evaluate_batch(stream, batch)[stream])
    return v.float().cpu().numpy().reshape(-1), batch["sample.goal"].cpu().numpy()


def watch(model, source, mixture, m, episode, last, embodiment_id, stream, batch_size=16):
    """One episode through the model: V and the rows left at every step, the state's
    cameras at every step and the goal's, as JPEGs, and the camera names."""
    import torch

    member = mixture.members[m]
    values, left, shots, goal, cams = [], [], [], None, None
    for start in range(0, last + 1, batch_size):
        items = [source[(m, episode, k)] for k in range(start, min(start + batch_size, last + 1))]
        for item in items:
            item["embodiment_id"] = torch.tensor(embodiment_id)
        if goal is None:
            first = items[0]
            slots = [i for i in range(first[IMAGES].shape[1]) if bool(first["view_valid"][i])]
            index = [int(first["camera_uid"][i]) - int(mixture.camera_offset[m]) for i in slots]
            cams = [member.cameras[c].name for c in index]
            goal = [(cam, _jpeg(first[IMAGES][1, i])) for cam, i in zip(cams, slots)
                    if bool(first["goal_view_valid"][i])]
        shots += [[_jpeg(item[IMAGES][0, i]) for i in slots] for item in items]
        v, rows = predict(model, stream, items)
        values.append(v)
        left.append(rows)
    return np.concatenate(values), np.concatenate(left), shots, goal, cams


def values_main(args):
    from omegaconf import OmegaConf

    from thesis.datasets import build_dataset
    from thesis.experiments.eval.value_progress import progress_metrics

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg, step = load_model(args.checkpoint, proprio=not args.no_proprio)
    gamma, unit, fps = float(cfg.algorithm.gamma), int(cfg.algorithm.chunk), float(cfg.algorithm.fps)

    # only the drawn members are opened, so each one's embodiment id is restored to its
    # place in the checkpoint's full member list
    everyone = list(cfg.dataset.members)
    rng = np.random.default_rng(args.seed)
    pool = args.members or everyone
    unknown = sorted(set(pool) - set(everyone))
    if unknown:
        raise ValueError(f"not members of the checkpoint's mixture: {unknown}")
    names = [pool[i] for i in sorted(rng.choice(len(pool), size=args.episodes, replace=False).tolist())]
    dcfg = OmegaConf.merge(cfg.dataset, {"samples": {"goal": {"type": "final"}}, "members": names})
    source = build_dataset(dcfg, norm_stats_override=model.norm_stats, augment=False, split="val")
    mixture = source
    while hasattr(mixture, "dataset"):
        mixture = mixture.dataset

    watched = []
    for m, name in enumerate(names):
        episode, last = pick_episode(mixture.members[m], rng, args.min_steps, args.max_steps)
        v, left, shots, goal, cams = watch(model, source, mixture, m, episode, last,
                                           everyone.index(name), args.stream)
        if not (np.isfinite(v).all() and len(v) == last + 1 and left[-1] == 0):
            raise ValueError(f"{name} episode {episode}: {len(v)} values for {last + 1} steps, "
                             f"last rows to goal {left[-3:]}")
        scores = progress_metrics({0: (left, v)}, gamma, unit, fps)
        watched.append({"name": name, "episode": episode, "v": v, "left": left, "shots": shots,
                        "goal": goal, "cams": cams, "scores": scores,
                        "title": f"{name}, held-out episode {episode}", "clock": "episode time (s)"})
        print(f"{name} episode {episode}: {last + 1} steps ({(last + 1) / fps:.0f} s), cameras {cams}, "
              f"voc {scores['progress/voc']:.3f}, pearson {scores['progress/pearson']:.3f}, "
              f"mae {scores['progress/mae_s']:.1f} s", flush=True)
    with open(out_dir / WATCHED, "wb") as f:
        pickle.dump({"step": step, "gamma": gamma, "unit": unit, "fps": fps, "episodes": watched}, f)
    print(f"wrote {out_dir / WATCHED}", flush=True)


def moving_frames(source, episode, joints, threshold, window_s=0.2):
    """The episode's frames, ascending, where a call is running and one of the first `joints`
    state dims (its joint positions) changes by more than `threshold` over `window_s`."""
    import pandas as pd

    from thesis.datasets.agent_transcripts import build_episode

    first, length = int(source.first_row[episode]), int(source.lengths[episode])
    files = sorted((source.root / "data").glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "language_events"])
                    for f in files])
    df = df[df.episode_index == episode].sort_values("frame_index")
    events = [(f, list(rows)) for f, rows in zip(df.frame_index, df.language_events)
              if rows is not None and len(rows)]
    executing = np.zeros(length, bool)
    for turn in build_episode(events, length)["turns"]:
        if turn["has_call"]:
            executing[turn["frame_before"]:turn["frame_after"] + 1] = True
    q = source.column("observation.state")[first:first + length, :joints]
    half = max(1, round(window_s * source.fps / 2))
    ahead = np.minimum(np.arange(length) + half, length - 1)
    behind = np.maximum(np.arange(length) - half, 0)
    moving = np.abs(q[ahead] - q[behind]).max(1) > threshold
    request = json.loads(next(r["content"] for _, rows in events for r in rows if r["role"] == "user"))
    return np.flatnonzero(executing & moving), executing, request


def rollout_main(args):
    import torch
    import torch.nn.functional as F

    from thesis.datasets.mixture.embodiment import VIEW_IDS
    from thesis.datasets.mixture.source import LeRobotV3Source
    from thesis.experiments.eval.value_progress import progress_metrics

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source, episode = LeRobotV3Source(args.dataset), args.episode
    cams = [c.split(":") for c in args.cameras]
    kept, executing, request = moving_frames(source, episode, args.joints, args.threshold)
    if not len(kept):
        raise ValueError(f"episode {episode}: the arm never moves during a call")

    model, cfg, step = load_model(args.checkpoint, proprio=False)
    gamma, unit, fps = float(cfg.algorithm.gamma), int(cfg.algorithm.chunk), float(cfg.algorithm.fps)
    slots, size = int(cfg.algorithm.views), tuple(cfg.dataset.image_size)
    # an image stack is the current step, then a row per sampler in the algorithm's order:
    # the model finds the goal by that place, so every row is filled (the others with the goal)
    stack_rows = 1 + len(cfg.algorithm.samples)
    if len(cams) > slots:
        raise ValueError(f"{len(cams)} cameras for the model's {slots} slots")
    # the kept frames play as one continuous clip, read at the model's step rate
    frames = kept[np.round(np.arange(0, len(kept), source.fps / fps)).astype(int).clip(max=len(kept) - 1)]
    n = len(frames)

    def resize(x):
        x = F.interpolate(x.float(), size=size, mode="bilinear", antialias=True, align_corners=False)
        return x.round().clamp(0, 255).to(torch.uint8)

    goals = torch.zeros(slots, 3, *size, dtype=torch.uint8)
    goal_valid, view_valid = torch.zeros(slots, dtype=torch.bool), torch.zeros(slots, dtype=torch.bool)
    view_id = torch.zeros(slots, dtype=torch.long)
    for i, (cam, view) in enumerate(cams):
        view_valid[i], view_id[i] = True, VIEW_IDS[view]
        refs = [r for r in request["images"] if r["label"].startswith("goal ") and f"seen from {cam} " in r["label"]]
        if refs and (args.goal_cameras is None or cam in args.goal_cameras):
            bgr = cv2.imread(str(source.root / refs[0]["path"]))
            goals[i] = resize(torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)[None])[0]
            goal_valid[i] = True
    if not goal_valid.any():
        raise ValueError(f"episode {episode} was given no goal image from {[c for c, _ in cams]}")

    values, shots = [], []
    for start in range(0, n, 16):
        rows = frames[start:start + 16]
        images = torch.zeros(len(rows), stack_rows, slots, 3, *size, dtype=torch.uint8)
        images[:, 1:] = goals
        for i, (cam, _) in enumerate(cams):
            images[:, 0, i] = resize(source.frames(f"observation.images.{cam}", episode, rows))
        items = [{IMAGES: images[j], "observation.state": torch.zeros(1, int(cfg.algorithm.pad_size)),
                  "embodiment_id": torch.tensor(0), "view_id": view_id, "view_valid": view_valid,
                  "goal_view_valid": goal_valid, "sample.goal": torch.tensor(n - 1 - start - j)}
                 for j in range(len(rows))]
        values.append(predict(model, args.stream, items)[0])
        shots += [[_jpeg(images[j, 0, i]) for i in range(len(cams))] for j in range(len(rows))]
    v, left = np.concatenate(values), np.arange(n)[::-1].copy()
    if not np.isfinite(v).all():
        raise ValueError(f"episode {episode}: non-finite values")
    scores = progress_metrics({0: (left, v)}, gamma, unit, fps)
    success = bool(source.column("next.success")[int(source.first_row[episode] + source.lengths[episode]) - 1, 0])
    name = source.root.name
    print(f"{name} episode {episode} ({'success' if success else 'failed'}): "
          f"{source.lengths[episode] / source.fps:.0f} s recorded, {executing.sum() / source.fps:.0f} s in calls, "
          f"{len(kept) / source.fps:.0f} s of them moving, {n} steps; voc {scores['progress/voc']:.3f}, "
          f"pearson {scores['progress/pearson']:.3f}, mae {scores['progress/mae_s']:.1f} s; "
          f"V first {v[:5].mean():.3f}, last {v[-5:].mean():.3f}", flush=True)
    watched = [{"name": name, "episode": episode, "v": v, "left": left, "shots": shots,
                "goal": [(cam, _jpeg(goals[i])) for i, (cam, _) in enumerate(cams) if goal_valid[i]],
                "cams": [cam for cam, _ in cams], "scores": scores, "frames": frames,
                "title": f"{name}, episode {episode} ({'success' if success else 'failed'})",
                "clock": "time in motion (s)"}]
    with open(out_dir / WATCHED, "wb") as f:
        pickle.dump({"step": step, "gamma": gamma, "unit": unit, "fps": fps, "episodes": watched}, f)
    print(f"wrote {out_dir / WATCHED}", flush=True)


def plot_image(es, v, left, gamma, unit, fps, step, title, clock, width_px, height_px):
    """The value curve as an RGB image, and a function from (step, value) to its pixel."""
    dpi = 100
    fig, ax = es.figure(width_px / dpi, height_px / dpi)
    fig.set_dpi(dpi)
    t = np.arange(len(v)) / fps
    ax.plot(t, gamma ** (left / unit), color=es.PINK, linestyle="--", linewidth=1.6,
            label="time actually left", zorder=2)
    ax.plot(t, v, color=es.GREEN, linewidth=2.0, label=f"V(s, goal), step {step // 1000}k", zorder=3)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(clock)
    ax.set_ylabel("value to goal")
    ax.set_title(title, loc="left", fontsize=10, pad=24)
    es.legend(ax)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    trans, height = ax.transData, img.shape[0]

    def at(k, y):
        x, yy = trans.transform((k / fps, y))
        return int(round(x)), int(round(height - yy))

    return img, at


def tile(rgb, size, label):
    out = cv2.resize(np.ascontiguousarray(rgb), size, interpolation=cv2.INTER_LINEAR)
    (w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(out, (0, 0), (w + 12, 26), (255, 255, 255), -1)
    cv2.putText(out, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def render_main(args):
    import av

    sys.path.insert(0, str(Path.home() / "projects/paper-figures"))
    import erykstyle as es

    out_dir = Path(args.out_dir)
    with open(out_dir / WATCHED, "rb") as f:
        data = pickle.load(f)
    step, gamma, unit, fps = data["step"], data["gamma"], data["unit"], data["fps"]
    green = tuple(int(es.GREEN[i:i + 2], 16) for i in (1, 3, 5))
    for ep in data["episodes"]:
        v, left, shots, goal, cams = ep["v"], ep["left"], ep["shots"], ep["goal"], ep["cams"]
        tiles = len(cams) + len(goal)
        width = 1280 if tiles <= 2 else 1920
        tw = width // tiles
        th = tw * 3 // 4
        title = f"{ep['title']}: VOC {ep['scores']['progress/voc']:.2f}"
        plot, at = plot_image(es, v, left, gamma, unit, fps, step, title, ep["clock"], width, 440)
        goal_tiles = [tile(_unjpeg(b), (tw, th), f"goal: {cam}") for cam, b in goal]
        path = out_dir / f"value_{ep['name']}_ep{ep['episode']}.mp4"
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=int(fps))
            height = th + plot.shape[0]
            stream.width, stream.height, stream.pix_fmt = width, height + height % 2, "yuv420p"
            stream.options = {"crf": "18"}
            for k in range(len(v)):
                now = [tile(_unjpeg(b), (tw, th), f"now: {cam}") for cam, b in zip(cams, shots[k])]
                p = plot.copy()
                x, y = at(k, v[k])
                cv2.line(p, (x, at(k, 1.02)[1]), (x, at(k, 0.0)[1]), (200, 200, 200), 1, cv2.LINE_AA)
                cv2.circle(p, (x, y), 8, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(p, (x, y), 6, green, -1, cv2.LINE_AA)
                frame = np.full((stream.height, stream.width, 3), 255, np.uint8)
                top = np.concatenate(now + goal_tiles, 1)
                frame[:th, :top.shape[1]] = top
                frame[th:th + p.shape[0], :p.shape[1]] = p
                container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            container.mux(stream.encode())
        print(f"wrote {path} ({len(v)} frames, {stream.width}x{stream.height})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    passes = parser.add_subparsers(dest="pass_", required=True)
    values = passes.add_parser("values", help="run the model over random held-out episodes (GPU)")
    values.add_argument("checkpoint")
    values.add_argument("out_dir")
    values.add_argument("--seed", type=int, default=0)
    values.add_argument("--episodes", type=int, default=3, help="one from each of this many members")
    values.add_argument("--members", nargs="+", help="draw from these members only (default: all)")
    values.add_argument("--min-steps", type=int, default=20)
    values.add_argument("--max-steps", type=int, default=300)
    values.add_argument("--stream", default="value")
    values.add_argument("--no-proprio", action="store_true", help="mask the state's proprio token")
    values.set_defaults(run=values_main)
    rollout = passes.add_parser("rollout", help="run the model over a recorded agent episode (GPU)")
    rollout.add_argument("checkpoint")
    rollout.add_argument("dataset", help="root of the agent harness's LeRobot dataset")
    rollout.add_argument("out_dir")
    rollout.add_argument("--episode", type=int, required=True)
    rollout.add_argument("--cameras", nargs="+", default=["zed_left:default", "wrist_cam:wrist"],
                         help="camera:view id (datasets/mixture/embodiment.py VIEW_IDS)")
    rollout.add_argument("--goal-cameras", nargs="+",
                         help="show the goal from these cameras only (default: every one it was given from)")
    rollout.add_argument("--joints", type=int, default=7, help="leading state dims that are joint positions")
    rollout.add_argument("--threshold", type=float, default=0.6,
                         help="joint change over 0.2 s that counts as moving (deg)")
    rollout.add_argument("--stream", default="value")
    rollout.set_defaults(run=rollout_main)
    render = passes.add_parser("render", help="draw the videos of a finished values pass")
    render.add_argument("out_dir")
    render.set_defaults(run=render_main)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
