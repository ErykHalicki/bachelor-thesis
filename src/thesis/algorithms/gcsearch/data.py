"""Offline episodes for pretraining: (obs dict with one row per stored observation, normalized
env actions (n * stride, A), snapshots or None), read in the layout the env records online.

    pusht_npz     states-only Push-T (`thesis.datasets.states`): every env step, snapshot = the row
    ocbench_npz   OCBench `.npz` shards (or their `-pixels.npy` sidecars). Dense state files give
                  every step; visual files store frames every `observation_interval` steps,
                  which must equal the env's obs_stride (one frame per chunk). A trailing
                  off-grid final frame is dropped. Snapshots come from qpos/qvel when stored.
"""

import glob
import os

import numpy as np
import torch


def pusht_episodes(cfg, env, rng):
    from thesis.datasets.states import Trajectories

    traj = Trajectories.load(cfg["path"])
    ids = np.arange(traj.num_episodes)
    if cfg.get("episodes"):
        ids = rng.choice(ids, int(cfg["episodes"]), replace=False)
    for e in ids:
        start, n = traj.ep_offset[e], traj.ep_len[e]
        rows = torch.as_tensor(traj.state[start: start + n], dtype=torch.float32)
        acts = torch.as_tensor(traj.action[start: start + n - 1] / env.action_scale, dtype=torch.float32)
        yield int(e), {"state": rows}, acts, rows


def _paths(cfg, env):
    path = cfg.get("path")
    if path is None:
        import ocbench

        found, _ = ocbench.download_datasets(env.env_name, cfg.get("root"), cfg.get("num_shards"))
        return [str(p) for p in found]
    paths = []
    for p in [path] if isinstance(path, str) else path:
        p = os.path.expanduser(p)
        p = os.path.join(p, "*.npz") if os.path.isdir(p) else p
        paths += sorted(q for q in glob.glob(p) if not q.endswith("-val.npz"))
    if not paths:
        raise FileNotFoundError(f"no OCBench shards at {path}")
    return paths


def ocbench_episodes(cfg, env, rng):
    keep = int(cfg["episodes"]) if cfg.get("episodes") else None
    cams = list(cfg.get("cameras", ["front", "side", "wrist"]))
    yielded = 0
    for path in _paths(cfg, env):
        data = np.load(path)
        K = int(data["observation_interval"]) if "observation_interval" in data.files else 1
        ends = np.flatnonzero(data["terminals"]) + 1
        starts = np.concatenate([[0], ends[:-1]])
        lengths = ends - starts
        ob_rows = (lengths + K - 1) // K + 1
        ob_starts = np.concatenate([[0], np.cumsum(ob_rows)[:-1]])
        actions = data["actions"].astype(np.float32)
        qpos = data["qpos"] if "qpos" in data.files else None
        qvel = data["qvel"] if "qvel" in data.files else None
        sidecar = path[: -len(".npz")] + "-pixels.npy"
        obs_all = np.load(sidecar, mmap_mode="r") if os.path.exists(sidecar) else data["observations"]
        pixels = obs_all.dtype == np.uint8
        cam_idx = None
        if pixels:
            assert env.observation == "pixels", f"{path} holds frames; use an env with observation: pixels"
            assert K == env.obs_stride, f"{path} stores a frame every {K} steps, the env every {env.obs_stride}"
            cam_idx = [cams.index(c.split("/")[-1]) for c in env.cameras]
        else:
            assert K == 1 and env.observation == "state", f"{path}: sparse or state data needs a state env"
        for e in range(len(lengths)):
            L, s0, o0 = int(lengths[e]), int(starts[e]), int(ob_starts[e])
            n = L // K
            if n < 1:
                continue
            steps = np.arange(n + 1) * K
            snaps = None
            if qpos is not None and qvel is not None:
                idx = s0 + np.minimum(steps, L - 1)
                snaps = torch.as_tensor(np.concatenate([qpos[idx], qvel[idx]], 1), dtype=torch.float32)
            frames = np.asarray(obs_all[o0: o0 + n + 1])
            if pixels:
                frames = frames[:, None] if frames.ndim == 4 else frames
                assert snaps is not None, f"{path}: pixel episodes need qpos/qvel for proprioception"
                obs = {"pixels": torch.as_tensor(frames[:, cam_idx]), "proprio": env.proprio(snaps)}
            else:
                obs = {"state": torch.as_tensor(frames, dtype=torch.float32)}
            acts = torch.as_tensor(actions[s0: s0 + n * K] / env.action_scale)
            yield yielded, obs, acts, snaps
            yielded += 1
            if keep and yielded >= keep:
                return


def episodes(cfg, env, rng):
    kind = cfg["source"]
    if kind == "pusht_npz":
        return pusht_episodes(cfg, env, rng)
    if kind == "ocbench_npz":
        return ocbench_episodes(cfg, env, rng)
    raise ValueError(f"unknown pretraining source '{kind}'; known: pusht_npz, ocbench_npz")


@torch.no_grad()
def fill(buffer, encoder, source, max_episodes=None):
    """Encode every episode of `source` into `buffer`; returns the episode ids added."""
    ids = []
    for eid, obs, acts, snaps in source:
        z = encoder({k: v.to(buffer.device) for k, v in obs.items()})
        buffer.add(z, acts, None if snaps is None else snaps.to(buffer.device), index=False)
        ids.append(eid)
        if max_episodes and len(ids) >= max_episodes:
            break
    buffer.reindex()
    return ids
