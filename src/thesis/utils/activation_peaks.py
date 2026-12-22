"""The largest activation a model's modules produce, for warning before fp16 overflows.

fp16's largest finite value is 65504. A module whose output creeps toward it trains fine
until a rare input carries it over, and from then on that input gives inf and NaN. The
creep shows long before: `ActivationPeaks` records the largest |output| of every module
on the forward passes it is armed for, and the training loop arms it on the batches it
logs, so the cost is one batch in `log_every`.
"""

import torch

FP16_MAX = 65504.0


class ActivationPeaks:
    """`dtypes`, if given, limits the record to outputs of those dtypes: under fp16 autocast
    only the half-precision outputs can overflow, and a layer kept in fp32 on purpose may
    run well past 65504."""

    def __init__(self, model, dtypes=None):
        self.dtypes = tuple(dtypes) if dtypes else None
        self.armed = False
        self.peaks = {}
        self.handles = [module.register_forward_hook(self._hook(name))
                        for name, module in model.named_modules() if name]

    def _hook(self, name):
        def record(module, inputs, output):
            if not self.armed:
                return
            tensors = [output] if torch.is_tensor(output) else (
                [t for t in output if torch.is_tensor(t)] if isinstance(output, (tuple, list))
                else [])
            for t in tensors:
                if t.is_floating_point() and t.numel() and (
                        self.dtypes is None or t.dtype in self.dtypes):
                    # non-finite values are the guard's business; their absence here keeps
                    # one inf from hiding how close the rest came
                    peak = t.detach().abs().nan_to_num(nan=0.0, posinf=0.0).amax().float()
                    prev = self.peaks.get(name)
                    self.peaks[name] = peak if prev is None else torch.maximum(prev, peak)
        return record

    def arm(self):
        self.armed = True

    def disarm(self):
        self.armed = False

    def take(self, top=3):
        """[(module, peak)] of the `top` largest since the last take, largest first, and
        reset. One host sync."""
        if not self.peaks:
            return []
        names = list(self.peaks)
        values = torch.stack([self.peaks[n] for n in names]).tolist()
        self.peaks = {}
        return sorted(zip(names, values), key=lambda kv: -kv[1])[:top]

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
