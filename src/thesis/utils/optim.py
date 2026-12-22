from omegaconf import OmegaConf
import torch

_OPTIMIZERS = {
    "adamw": torch.optim.AdamW,
    "adam": torch.optim.Adam,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
}


def build_optimizer(params, cfg):
    """`decay_vectors: false` puts every parameter of fewer than 2 dims (norm gains, biases)
    in a group of its own without weight decay, as DeiT, MAE and timm do: decay there pulls
    a norm's gain toward 0 and regularizes nothing."""
    kwargs = OmegaConf.to_container(cfg, resolve=True)
    name = kwargs.pop("name").lower()
    decay_vectors = kwargs.pop("decay_vectors", True)
    if name not in _OPTIMIZERS:
        raise ValueError(f"unknown optimizer '{name}'. available: {list(_OPTIMIZERS)}")
    if not decay_vectors:
        params = list(params)
        if params and isinstance(params[0], dict):
            raise ValueError("decay_vectors: false needs a flat parameter list, not groups")
        params = [{"params": [p for p in params if p.ndim >= 2]},
                  {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
    return _OPTIMIZERS[name](params, **kwargs)


def build_lr_scheduler(optimizer, warmup_steps, total_steps, schedule="cosine",
                       rewarm_from=None):
    """Linear warmup then cosine decay to 0 — the Diffusion Policy schedule — or, with
    `schedule="constant"`, warmup then a flat LR (OCBench's Adam at 1e-4; RoboJEPA's
    stable phase), or `"linear"`, warmup then a straight line to 0 at `total_steps`
    (RoboJEPA's cooldown, run as its own job from the stable phase's checkpoint).

    `rewarm_from=<step>` ramps the LR up again over `warmup_steps` from that step, on top
    of the schedule: for a resume whose optimizer moments were dropped, where full-size
    updates from empty moments would jolt the weights."""
    import math

    assert schedule in ("cosine", "constant", "linear"), f"unknown lr schedule '{schedule}'"

    def base(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        if schedule == "constant":
            return 1.0
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        if schedule == "linear":
            return max(0.0, 1.0 - p)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    def fn(step):
        if rewarm_from is not None and step >= rewarm_from:
            return base(step) * min(1.0, (step - rewarm_from + 1) / max(1, warmup_steps))
        return base(step)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


class EMA:
    """Exponential moving average of model weights; eval/checkpoint use the EMA copy
    (Diffusion Policy deploys the EMA model, not the raw one).
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                s.copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow)
