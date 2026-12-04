"""The `policy` session kind of the remote server (utils/wire.py `Server`, run by
scripts/serve.py): remote inference for on-robot rollouts.

The client (`experiments/eval/lerobot.py` with `server:` set, through chunking.py
`RemoteDriver`) opens a session naming the wandb run to serve and describing the
observation columns its robot produces; this side downloads that run's checkpoint,
rebuilds the model from the config the run stored at train time, and answers action
chunks until the session closes. Nothing about a robot is configured here, and the model
is never wrapped in a LeRobot policy class.

Preprocessing is the same ChunkDriver the in-process path uses, so a remote rollout and a
local one feed the model identical tensors. Whether the client replans synchronously or
prefetches while it plays (`eval.inference.mode`) is the client's business.

Models are cached per (run, overrides) for the life of the process, so reconnecting costs
one handshake, not another download and rebuild.
"""

import threading
import time
from pathlib import Path

from thesis.utils.wire import ErrorCode, ProtocolError

CHECKPOINT_DIR = Path("outputs/served")
_CACHE = {}
_MODEL_LOCK = threading.Lock()


def merge_model_overrides(stored, overrides):
    """Apply dotlist overrides (the client's `model_overrides` + the server's --override)
    to a checkpoint's stored config. Only `algorithm.*` keys are accepted: everything else
    the server decides from the stored config, and a dataset/experiment override here
    would silently do nothing."""
    from omegaconf import OmegaConf

    clean = [str(o).lstrip("+") for o in overrides]
    bad = [o for o in clean if not o.startswith("algorithm.")]
    if bad:
        raise ValueError(f"model_overrides must target algorithm.*: {bad}")
    return OmegaConf.merge(stored, OmegaConf.from_dotlist(clean)) if clean else stored


def load_model(run_path, device, cache, overrides=()):
    """Build the model a wandb run trained and restore its latest checkpoint, or the
    version named by a `:<alias>` suffix (`<entity>/<project>/<id>:best`).

    The algorithm section comes from the config the run stored, never from a local yaml,
    so the rebuild cannot drift from what actually trained. A client may adjust
    inference-only algorithm keys per session via `model_overrides`
    (e.g. `algorithm.num_flow_steps=10`); models are cached per (run, overrides) pair.
    """
    key = (run_path, tuple(str(o) for o in overrides))
    if key in cache:
        return cache[key]

    from thesis.algorithms import build_algorithm
    from thesis.utils.checkpoint import load_checkpoint
    from thesis.utils.ckpt_utils import config_from_checkpoint, download_latest_checkpoint, split_alias

    print(f"loading {run_path} ...", flush=True)
    run, alias = split_alias(run_path)
    path = download_latest_checkpoint(run, CHECKPOINT_DIR, alias=alias)
    # the embedded config preserves the declaration order the model's token and rope
    # layouts were trained with
    stored = config_from_checkpoint(path)
    if stored is None:
        raise ValueError(f"{path} embeds no run config; retrain or re-save it")
    stored = merge_model_overrides(stored, overrides)
    model = build_algorithm(stored.algorithm)
    step = load_checkpoint(model, None, path)
    model = model.to(device).eval()
    print(f"serving {run_path} @ step {step} on {device} "
          f"(overrides: {list(overrides) or 'none'})", flush=True)
    cache[key] = (model, step)
    return cache[key]


class PolicySession:
    """OPEN -> a ChunkDriver over the run's model. The client's own eval knobs
    (image_size, columns, slices, action_filter) and its robot's observation schema arrive
    here, so every field and column decision is made once, on this side, and the client is
    told only which columns to buffer and at which offsets. Model knobs arrive as
    `model_overrides`; `options` (the server's flags) carry the device and the server's own
    overrides."""

    def __init__(self, body, options):
        from thesis.experiments.eval.chunking import ChunkDriver

        device = options.get("device")
        if device is None:
            import torch

            device = options["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        overrides = [*(options.get("overrides") or ()), *(body.get("model_overrides") or ())]
        with _MODEL_LOCK:
            model, step = load_model(body["run"], device, _CACHE, overrides=overrides)
            if hasattr(model, "set_actor"):
                # per session on the cached model: None restores the config's own actor
                model.set_actor(body.get("act"))
            elif body.get("act") is not None:
                raise ProtocolError(ErrorCode.INCOMPATIBLE,
                                    f"{type(model).__name__} has one way to act; it takes no eval actor")
        keys = ("image_size", "columns", "slices", "action_filter", "execute_len", "task", "goal_state")
        cfg = {k: body.get(k) for k in keys}
        cfg["goal_images"] = dict(body.get("goal_images") or {})
        self.driver = ChunkDriver(model, cfg, body["obs_features"])
        self.label = body["run"]
        print(f"session: execute_len={self.driver.execute_len}", flush=True)
        self.accepted = {
            "run": body["run"],
            "step": step,
            "columns": self.driver.columns,
            "offsets": self.driver.offsets,
            "execute_len": self.driver.execute_len,
            # only the client knows where an episode started, so it is told which offsets
            # to send rather than the server guessing
            "action_offsets": self.driver.action_offsets,
        }

    def observe(self, body):
        """OBSERVATION -> ACTION body: the window's frames (images already decoded by the
        codec) and the executed actions, through the session's ChunkDriver."""
        started = time.perf_counter()
        self.driver.steps_taken = body.get("t")
        with _MODEL_LOCK:
            actions = self.driver.predict_window(list(body["frames"]), list(body.get("actions") or []))
        return {"actions": list(actions), "compute_s": time.perf_counter() - started}

    def call(self, method, args):
        raise ProtocolError(ErrorCode.UNSUPPORTED, "a policy session answers OBSERVATION only")

    def close(self):
        pass
