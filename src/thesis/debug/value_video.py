"""Videos of a goal-conditioned value watching held-out episodes of a mixture dataset.

On top, the cameras the model sees at the current step and the goal, which is the episode's
own final frame. Below, V(s_t, g) over the episode with a dot at the current step. The
dashed line is what a perfect estimate of the time actually left would read,
gamma ** (steps left). One video per episode, at the dataset's step rate.

Episodes are drawn at random: `--episodes` members of the checkpoint's mixture (or of
`--members`, for a length only some of them reach), then one held-out episode of each
between `--min-steps` and `--max-steps` long.

It runs as two passes so each fits a small Slurm job beside a training run. `values` needs
a GPU: it builds the model there, reads the episodes and writes `watched.pkl`. `render`
needs none: it draws the videos from that file.

    python -m thesis.debug.value_video values <checkpoint.pt> <out dir> --seed 0
    python -m thesis.debug.value_video render <out dir>

The plot is erykstyle, from ~/projects/paper-figures.
"""

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGES = "observation.images"
WATCHED = "watched.pkl"


def _jpeg(chw):
    rgb = chw.permute(1, 2, 0).numpy()
    return cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]


def _unjpeg(buf):
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


def load_model(path):
    """(model, config, step) of a checkpoint, built on the GPU. The checkpoint holds the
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


def watch(model, source, mixture, m, episode, last, embodiment_id, stream, batch_size=16):
    """One episode through the model: V and the rows left at every step, the state's
    cameras at every step and the goal's, as JPEGs, and the camera names."""
    import torch

    member = mixture.members[m]
    values, left, shots, goal, cams = [], [], [], None, None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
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
            batch = {k: torch.stack([item[k] for item in items]).cuda() for k in items[0]}
            v = model.linked(stream, model.evaluate_batch(stream, batch)[stream])
            values.append(v.float().cpu().numpy().reshape(-1))
            left.append(batch["sample.goal"].cpu().numpy())
    return np.concatenate(values), np.concatenate(left), shots, goal, cams


def values_main(args):
    from omegaconf import OmegaConf

    from thesis.datasets import build_dataset
    from thesis.experiments.eval.value_progress import progress_metrics

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg, step = load_model(args.checkpoint)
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
                        "goal": goal, "cams": cams, "scores": scores})
        print(f"{name} episode {episode}: {last + 1} steps ({(last + 1) / fps:.0f} s), cameras {cams}, "
              f"voc {scores['progress/voc']:.3f}, pearson {scores['progress/pearson']:.3f}, "
              f"mae {scores['progress/mae_s']:.1f} s", flush=True)
    with open(out_dir / WATCHED, "wb") as f:
        pickle.dump({"step": step, "gamma": gamma, "unit": unit, "fps": fps, "episodes": watched}, f)
    print(f"wrote {out_dir / WATCHED}", flush=True)


def plot_image(es, v, left, gamma, unit, fps, step, title, width_px, height_px):
    """The value curve as an RGB image, and a function from (step, value) to its pixel."""
    dpi = 100
    fig, ax = es.figure(width_px / dpi, height_px / dpi)
    fig.set_dpi(dpi)
    t = np.arange(len(v)) / fps
    ax.plot(t, gamma ** (left / unit), color=es.PINK, linestyle="--", linewidth=1.6,
            label="time actually left", zorder=2)
    ax.plot(t, v, color=es.GREEN, linewidth=2.0, label=f"V(s, final frame), step {step // 1000}k", zorder=3)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("episode time (s)")
    ax.set_ylabel("value to final frame")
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
        title = f"{ep['name']}, held-out episode {ep['episode']}: VOC {ep['scores']['progress/voc']:.2f}"
        plot, at = plot_image(es, v, left, gamma, unit, fps, step, title, width, 440)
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
    values.set_defaults(run=values_main)
    render = passes.add_parser("render", help="draw the videos of a finished values pass")
    render.add_argument("out_dir")
    render.set_defaults(run=render_main)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
