"""Keeps a training run from dying without saying so.

Under fp16 a GradScaler halves the loss scale on every step whose gradients are not
finite and doubles it only after `growth_interval` clean steps in a row. That is the
right response to overflow, which a smaller scale cures. It is the wrong one to a NaN that
no scale cures (a NaN loss, an inf from the data, a backward through sqrt(0)): if those
come more often than once per `growth_interval` steps the scale ratchets down until every
gradient rounds to zero in fp16, and the run keeps stepping, logging a loss and saving
checkpoints of weights that no longer move.

`StepGuard` sits in the training loop and:
- refuses a non-finite loss before backward, so it never reaches the scaler, and keeps the
  batch for a post-mortem (`dump`);
- holds the scale at or above `min_scale`, so it cannot decay into underflow;
- counts skipped steps, non-finite losses and zero-gradient steps over a sliding window
  and raises `DeadRunError` when any of them says the run is no longer training;
- reports the scale, gradient norm and counters for logging;
- round-trips its counters and the scaler through the checkpoint (`state_dict`).
"""

import math
from collections import deque
from pathlib import Path

import torch


class DeadRunError(RuntimeError):
    """The run is no longer training: stopping it is better than letting it go on."""


class StepGuard:
    def __init__(self, scaler=None, min_scale=128.0, window=1000, max_skip_fraction=0.05,
                 max_nonfinite_fraction=0.02, max_zero_grad_steps=50,
                 max_skips_at_floor=20, max_nonfinite_run=10, dump_dir=None, max_dumps=20):
        self.scaler = scaler
        self.min_scale = float(min_scale)
        self.window = int(window)
        self.max_skip_fraction = float(max_skip_fraction)
        self.max_nonfinite_fraction = float(max_nonfinite_fraction)
        self.max_zero_grad_steps = int(max_zero_grad_steps)
        self.max_skips_at_floor = int(max_skips_at_floor)
        self.max_nonfinite_run = int(max_nonfinite_run)
        self.nonfinite_run = 0
        self.dump_dir = Path(dump_dir) if dump_dir else None
        self.max_dumps = int(max_dumps)
        # one entry per attempted optimizer step: "ok", "skip" (non-finite gradients) or
        # "nonfinite" (non-finite loss, refused before backward)
        self.recent = deque(maxlen=self.window)
        self.totals = {"ok": 0, "skip": 0, "nonfinite": 0}
        self.zero_grad_run = 0
        self.skips_at_floor = deque(maxlen=self.window)
        self.dumps = 0
        self.grad_norm = None

    # --- the loss, before backward ------------------------------------------------------

    @staticmethod
    def finite(loss):
        return bool(torch.isfinite(loss.detach()).all())

    def refuse_loss(self, step):
        """Record a non-finite loss that was never backpropagated."""
        self._record("nonfinite")
        self.nonfinite_run += 1
        if self.nonfinite_run >= self.max_nonfinite_run:
            raise DeadRunError(
                f"step {step}: {self.nonfinite_run} batches in a row gave a non-finite loss. "
                f"A rare overflow does not repeat like that: the weights themselves are "
                f"probably non-finite. Refused batches are kept in {self.dump_dir}.")
        self._check(step)

    def dump(self, step, micro, batch, out, rerun_fp32=None):
        """Keep a refused batch, the loss terms it gave and, if `rerun_fp32` is given (a
        callable returning the loss dict without autocast), whether fp32 fixes it."""
        if self.dump_dir is None or self.dumps >= self.max_dumps:
            return None
        self.dumps += 1
        record = {"step": step, "micro": micro,
                  "terms": {k: float(v.detach()) for k, v in out.items()
                            if torch.is_tensor(v) and v.dim() == 0},
                  "nonfinite_inputs": nonfinite_fields(batch)}
        if rerun_fp32 is not None:
            try:
                with torch.no_grad():
                    fp32 = rerun_fp32()
                record["fp32_terms"] = {k: float(v) for k, v in fp32.items()
                                        if torch.is_tensor(v) and v.dim() == 0}
            except Exception as err:  # noqa: BLE001 - forensics must not kill the run
                record["fp32_error"] = repr(err)
        record["batch"] = {k: v.detach().cpu() if torch.is_tensor(v) else v
                           for k, v in batch.items()}
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        path = self.dump_dir / f"step{step}_micro{micro}.pt"
        torch.save(record, path)
        return path

    # --- the optimizer step -------------------------------------------------------------

    def after_step(self, step, grad_norm, skipped):
        """Record one attempted optimizer step: `grad_norm` after unscaling (the value
        clip_grad_norm_ returned), `skipped` whether the optimizer did not apply it."""
        norm = float(grad_norm) if grad_norm is not None else float("nan")
        self.grad_norm = norm
        self.nonfinite_run = 0
        self._record("skip" if skipped else "ok")
        if skipped:
            scale = self.scale()
            self.skips_at_floor.append(scale is not None and scale <= self.min_scale)
            self.zero_grad_run = 0
        else:
            self.skips_at_floor.append(False)
            self.zero_grad_run = self.zero_grad_run + 1 if norm == 0.0 else 0
        self._hold_floor()
        self._check(step)

    def scale(self):
        if self.scaler is None or not self.scaler.is_enabled():
            return None
        return float(self.scaler.get_scale())

    def _hold_floor(self):
        scale = self.scale()
        if self.scaler is not None and scale is not None and scale < self.min_scale:
            self.scaler.update(new_scale=self.min_scale)

    def _record(self, kind):
        self.recent.append(kind)
        self.totals[kind] += 1

    def _check(self, step):
        n = len(self.recent)
        # judge a fraction only over a full window, so the scaler's first calibration
        # skips (a few in a row from 65536) cannot trip it
        if n >= self.window:
            skip = sum(k == "skip" for k in self.recent) / n
            if skip > self.max_skip_fraction:
                raise DeadRunError(
                    f"step {step}: {skip:.1%} of the last {n} optimizer steps had non-finite "
                    f"gradients (limit {self.max_skip_fraction:.1%}; loss scale "
                    f"{self.scale()}). The weights are barely moving. If the scale sits at "
                    f"its floor ({self.min_scale}) this is not overflow but a NaN/inf the "
                    f"backward pass makes at any scale.")
            bad = sum(k == "nonfinite" for k in self.recent) / n
            if bad > self.max_nonfinite_fraction:
                raise DeadRunError(
                    f"step {step}: {bad:.1%} of the last {n} batches gave a non-finite loss "
                    f"(limit {self.max_nonfinite_fraction:.1%}). Refused batches are kept in "
                    f"{self.dump_dir}.")
        if sum(self.skips_at_floor) > self.max_skips_at_floor:
            raise DeadRunError(
                f"step {step}: {sum(self.skips_at_floor)} steps skipped for non-finite "
                f"gradients with the loss scale already at its floor ({self.min_scale}) in "
                f"the last {self.window}. Overflow would have stopped by now: the backward "
                f"pass makes a NaN/inf at any scale.")
        if self.zero_grad_run >= self.max_zero_grad_steps:
            raise DeadRunError(
                f"step {step}: the gradient norm has been exactly 0 for {self.zero_grad_run} "
                f"optimizer steps in a row (loss scale {self.scale()}). Nothing is "
                f"training: the gradients underflow, or the loss does not depend on any "
                f"trainable parameter.")

    # --- logging and checkpoints --------------------------------------------------------

    def metrics(self):
        out: dict[str, float] = {"train/skipped_steps": self.totals["skip"],
               "train/nonfinite_losses": self.totals["nonfinite"]}
        if self.grad_norm is not None and math.isfinite(self.grad_norm):
            out["train/grad_norm"] = self.grad_norm
        scale = self.scale()
        if scale is not None:
            out["train/loss_scale"] = scale
        return out

    def state_dict(self):
        state = {"totals": dict(self.totals)}
        if self.scaler is not None and self.scaler.is_enabled():
            state["scaler"] = self.scaler.state_dict()
        return state

    def load_state_dict(self, state):
        self.totals.update(state.get("totals", {}))
        if self.scaler is not None and self.scaler.is_enabled() and state.get("scaler"):
            # clamped in the state itself: a scaler that has not stepped yet holds its
            # scale lazily, and `update(new_scale=)` refuses it
            restored = dict(state["scaler"])
            restored["scale"] = max(float(restored.get("scale", self.min_scale)), self.min_scale)
            self.scaler.load_state_dict(restored)


def nonfinite_fields(batch):
    """{field: rows with a non-finite value} over a batch's floating-point tensors."""
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.is_floating_point() and value.dim() > 0:
            bad = ~torch.isfinite(value)
            if bad.any():
                out[key] = bad.reshape(bad.shape[0], -1).any(1).nonzero().flatten().tolist()
    return out


def stale_moments(optimizer):
    """Whether an Adam-family optimizer's state says the run had stopped training: every
    parameter's first moment exactly zero after at least one step. A checkpoint of a run
    whose gradients had underflowed carries this; resuming on it makes the first updates
    several times too large (the second moment has decayed toward zero as well)."""
    states = [s for s in optimizer.state.values() if "exp_avg" in s]
    if not states:
        return False
    return all(not bool(s["exp_avg"].any()) for s in states)
