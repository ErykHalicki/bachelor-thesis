"""States-only trajectories: every column of a LeWM-style HDF5 dataset except the pixels.

No frames are stored, so the whole Push-T dataset (2.3M steps) is ~100 MB in memory. Build
the file once:

    python -m thesis.datasets.states /mnt/hdd/pusht/pusht_expert_train.h5 /mnt/hdd/pusht/pusht_states.npz
"""

import argparse
from dataclasses import dataclass

import numpy as np
import torch

COLUMNS = ("state", "action", "episode_idx", "step_idx")


@dataclass
class Trajectories:
    state: np.ndarray
    action: np.ndarray
    episode: np.ndarray
    step: np.ndarray
    ep_offset: np.ndarray
    ep_len: np.ndarray

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["state"], z["action"], z["episode_idx"], z["step_idx"], z["ep_offset"], z["ep_len"])

    @property
    def num_episodes(self):
        return len(self.ep_len)

    def split_episodes(self, val_fraction=0.01, seed=0):
        """Episode ids for (train, val); the draw is fixed by `seed`."""
        ids = np.random.default_rng(seed).permutation(self.num_episodes)
        n_val = int(round(val_fraction * self.num_episodes))
        return np.sort(ids[n_val:]), np.sort(ids[:n_val])

    def action_stats(self):
        mean, std = self.action.mean(0), self.action.std(0)
        return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)

    def window_starts(self, episodes, num_steps, frameskip):
        """Rows from which `num_steps` model steps (each `frameskip` env steps) fit in the episode."""
        span = num_steps * frameskip
        starts = [self.ep_offset[e] + np.arange(max(0, self.ep_len[e] - span + 1)) for e in episodes]
        return np.concatenate(starts) if starts else np.zeros(0, np.int64)

    def window(self, starts, num_steps, frameskip):
        """States at every model step and the env actions of each step, concatenated.

        Returns state (B, T, S) and action (B, T, frameskip * A) for start rows `starts`.
        """
        starts = np.asarray(starts)
        steps = starts[:, None] + frameskip * np.arange(num_steps)[None]
        acts = steps[..., None] + np.arange(frameskip)
        a = self.action[acts]
        return self.state[steps], a.reshape(*steps.shape, -1)


def sample_tasks(traj, num_tasks, goal_offset=25, seed=42, episodes=None):
    """Start and goal rows drawn as LeWM draws its Push-T tasks.

    Every row with more than `goal_offset` steps left in its episode is a candidate (only
    rows of `episodes`, if given), and `default_rng(seed).choice` picks `num_tasks`.
    """
    valid = traj.step <= traj.ep_len[traj.episode] - goal_offset - 1
    if episodes is not None:
        valid &= np.isin(traj.episode, episodes)
    candidates = np.flatnonzero(valid)
    picks = np.random.default_rng(seed).choice(len(candidates) - 1, size=num_tasks, replace=False)
    rows = np.sort(candidates[picks])
    return {"row": rows, "start": traj.state[rows], "goal": traj.state[rows + goal_offset],
            "episode": traj.episode[rows]}


class WindowDataset(torch.utils.data.Dataset):
    """Training windows of state rows and action chunks; frames are rendered by the caller."""

    def __init__(self, traj, episodes, num_steps, frameskip):
        self.traj, self.num_steps, self.frameskip = traj, num_steps, frameskip
        self.starts = traj.window_starts(episodes, num_steps, frameskip)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        state, action = self.traj.window(self.starts[i: i + 1], self.num_steps, self.frameskip)
        return {"state": torch.from_numpy(state[0]), "action": torch.from_numpy(action[0])}


def extract(src, dst):
    import h5py
    import hdf5plugin  # noqa: F401  (registers the dataset's compression filters)

    with h5py.File(src, "r") as f:
        arrays = {k: f[k][:] for k in (*COLUMNS, "ep_offset", "ep_len")}
    np.savez(dst, **arrays)
    print(f"{dst}: {len(arrays['state'])} steps, {len(arrays['ep_len'])} episodes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src")
    p.add_argument("dst")
    a = p.parse_args()
    extract(a.src, a.dst)
