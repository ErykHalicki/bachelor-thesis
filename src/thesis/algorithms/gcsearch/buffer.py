"""Replay buffer of real episodes on the device: feature rows `stride` env steps apart, every
normalized env action between them, and optionally each row's simulator snapshot.

One decision is `chunk` env steps, `r = chunk // stride` rows. Training windows start at any
row; distances are counted in decisions, ceil(rows / r), so a goal less than a decision away
is one decision. With a `capacity` (in env steps) the oldest episodes are evicted, and the
storage is compacted when the evicted ones take more than half of it. Batches are drawn on
the device (episodes by inverse CDF) with no host synchronisation.
"""

import torch


class Buffer:
    def __init__(self, z_dim, action_dim, chunk, stride=1, snap_dim=0, capacity=0, device="cuda"):
        assert chunk % stride == 0, (chunk, stride)
        self.z_dim, self.action_dim, self.chunk, self.stride = z_dim, action_dim, chunk, stride
        self.r, self.snap_dim, self.capacity = chunk // stride, snap_dim, capacity
        self.device = torch.device(device)
        self.Z = torch.zeros(1 << 14, z_dim, device=self.device)
        self.S = torch.zeros(1 << 14, snap_dim, device=self.device)
        self.A = torch.zeros(1 << 14, action_dim, device=self.device)
        self.rows_used = self.acts_used = 0
        self.row_off, self.act_off, self.lens = [], [], []
        self.first = self.live = 0
        self._index()

    def __len__(self):
        return len(self.lens) - self.first

    @property
    def transitions(self):
        """Live env steps."""
        return self.live * self.stride

    @staticmethod
    def _grow(t, need):
        if need <= len(t):
            return t
        out = torch.zeros(max(need, 2 * len(t)), *t.shape[1:], device=t.device, dtype=t.dtype)
        out[: len(t)] = t
        return out

    def add(self, z, actions, snaps=None, index=True):
        """z (n + 1, Z) rows, actions (n * stride, A) normalized env actions, snaps (n + 1, D). With
        `index` False the sampling index is not rebuilt: call `reindex()` after a bulk load."""
        n = len(z) - 1
        if n < 1:
            return
        assert len(actions) == n * self.stride, (len(actions), n, self.stride)
        self.Z = self._grow(self.Z, self.rows_used + n + 1)
        self.S = self._grow(self.S, self.rows_used + n + 1)
        self.A = self._grow(self.A, self.acts_used + n * self.stride)
        self.Z[self.rows_used: self.rows_used + n + 1] = z.to(self.device, torch.float32)
        if self.snap_dim and snaps is not None:
            self.S[self.rows_used: self.rows_used + n + 1] = snaps.to(self.device, torch.float32)
        self.A[self.acts_used: self.acts_used + n * self.stride] = actions.to(self.device, torch.float32)
        self.row_off.append(self.rows_used)
        self.act_off.append(self.acts_used)
        self.lens.append(n)
        self.live += n
        self.rows_used += n + 1
        self.acts_used += n * self.stride
        while self.capacity and len(self) > 1 and self.transitions - self.lens[self.first] * self.stride >= self.capacity:
            self.live -= self.lens[self.first]
            self.first += 1
        if self.first and self.row_off[self.first] > self.rows_used // 2:
            self._compact()
        if index:
            self._index()

    def reindex(self):
        self._index()

    def _compact(self):
        r0, a0 = self.row_off[self.first], self.act_off[self.first]
        self.Z[: self.rows_used - r0] = self.Z[r0: self.rows_used].clone()
        self.S[: self.rows_used - r0] = self.S[r0: self.rows_used].clone()
        self.A[: self.acts_used - a0] = self.A[a0: self.acts_used].clone()
        self.row_off = [o - r0 for o in self.row_off[self.first:]]
        self.act_off = [o - a0 for o in self.act_off[self.first:]]
        self.lens = self.lens[self.first:]
        self.rows_used, self.acts_used, self.first = self.rows_used - r0, self.acts_used - a0, 0

    def _index(self):
        live = slice(self.first, len(self.lens))
        t = lambda x: torch.tensor(x[live], dtype=torch.long, device=self.device)
        self._lens, self._roff, self._aoff = t(self.lens), t(self.row_off), t(self.act_off)
        self._cw_any = torch.cumsum(self._lens.float(), 0)
        self._cw_chunk = torch.cumsum((self._lens - self.r + 1).clamp(min=0).float(), 0)

    def _episodes(self, cw, n, gen):
        u = torch.rand(n, generator=gen, device=self.device)
        return torch.searchsorted(cw, u * cw[-1], right=True).clamp(max=len(cw) - 1)

    def _u(self, n, gen):
        return torch.rand(n, generator=gen, device=self.device)

    def _chunks(self, first):
        """Normalized chunks of `chunk` env actions from flat action rows `first` -> (..., chunk * A)."""
        idx = first[..., None] + torch.arange(self.chunk, device=self.device)
        return self.A[idx].reshape(*first.shape, -1)

    def value_batch(self, n, gen):
        """Rows i < j, waypoint k = i + m * r; returns z_i, z_k, z_j and the gaps (i, k), (k, j) in decisions."""
        ep = self._episodes(self._cw_any, n, gen)
        L, off = self._lens[ep], self._roff[ep]
        i = (self._u(n, gen) * L).long()
        j = i + 1 + (self._u(n, gen) * (L - i)).long()
        d = (j - i + self.r - 1) // self.r
        m = (self._u(n, gen) * d).long()
        k = i + m * self.r
        return self.Z[off + i], self.Z[off + k], self.Z[off + j], m, d - m

    def policy_batch(self, n, gen):
        """The chunk executed from row i, the row a decision later, and a hindsight goal row j >= i + r."""
        ep = self._episodes(self._cw_chunk, n, gen)
        L, off, aoff, r = self._lens[ep], self._roff[ep], self._aoff[ep], self.r
        i = (self._u(n, gen) * (L - r + 1)).long()
        j = i + r + (self._u(n, gen) * (L - i - r + 1)).long()
        gap = (j - i + r - 1) // r
        return dict(z=self.Z[off + i], z_next=self.Z[off + i + r], z_goal=self.Z[off + j],
                    chunk=self._chunks(aoff + i * self.stride), gap=gap)

    def transition_batch(self, n, gen, k=1):
        """Windows of up to k consecutive decisions: rows (n, k + 1, Z), chunks (n, k, chunk * A), and
        a mask (n, k) of the decisions that fit in the episode (the first always does)."""
        ep = self._episodes(self._cw_chunk, n, gen)
        L, off, aoff, r = self._lens[ep], self._roff[ep], self._aoff[ep], self.r
        t = (self._u(n, gen) * (L - r + 1)).long()
        m = torch.clamp((L - t) // r, max=k)
        h = torch.arange(k + 1, device=self.device)[None]
        rows = self.Z[(off + t)[:, None] + torch.minimum(h, m[:, None]) * r]
        starts = (t[:, None] + torch.minimum(h[:, :k], m[:, None] - 1) * r) * self.stride
        return rows, self._chunks(aoff[:, None] + starts), (h[:, :k] < m[:, None]).float()

    def save(self, path):
        live = slice(self.first, len(self.lens))
        r0, a0 = self.row_off[self.first], self.act_off[self.first]
        torch.save({"Z": self.Z[r0: self.rows_used].cpu(), "S": self.S[r0: self.rows_used].cpu(),
                    "A": self.A[a0: self.acts_used].cpu(), "lens": self.lens[live],
                    "row_off": [o - r0 for o in self.row_off[live]], "act_off": [o - a0 for o in self.act_off[live]],
                    "shape": (self.z_dim, self.action_dim, self.chunk, self.stride, self.snap_dim)}, path)

    def load(self, path):
        """Append the episodes a `save` wrote (same row layout) after the ones already held."""
        d = torch.load(path, map_location="cpu")
        assert tuple(d["shape"]) == (self.z_dim, self.action_dim, self.chunk, self.stride, self.snap_dim), (
            f"{path} has layout {d['shape']}")
        for n, ro, ao in zip(d["lens"], d["row_off"], d["act_off"]):
            self.add(d["Z"][ro: ro + n + 1], d["A"][ao: ao + n * self.stride],
                     d["S"][ro: ro + n + 1] if self.snap_dim else None, index=False)
        self._index()

    def recent_rows(self, episodes):
        """Every row of the last `episodes` live episodes: z (N, Z) and snapshots (N, D)."""
        lo = self.row_off[max(self.first, len(self.lens) - episodes)]
        return self.Z[lo: self.rows_used], self.S[lo: self.rows_used]
