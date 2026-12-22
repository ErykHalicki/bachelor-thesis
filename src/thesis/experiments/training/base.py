import copy
import hashlib
import math
import signal
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ...datasets import build_dataset
from ...utils.checkpoint import (
    config_differences, load_checkpoint, load_pretrained_weights, run_ckpt_dir, save_checkpoint,
)
from ...utils.optim import EMA, build_lr_scheduler, build_optimizer
from ...utils.activation_peaks import FP16_MAX, ActivationPeaks
from ...utils.step_guard import StepGuard, stale_moments
from ...utils.wandb import log_eval, log_metrics, log_model_summary, read_summary, update_summary

# accelerate's own mixed_precision string, translated to the autocast dtype it implies
# (`"no"` -> None, full precision). Used wherever a training-owned autocast region
# (e.g. the encoding cache build) needs to match the run's configured precision rather
# than a hardcoded dtype.
_AMP_DTYPE = {"no": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def _release_cuda_cache():
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _append_digest(path, step, micro, batch):
    """One line per micro-batch: its step, index, and a sha256 over every field's name,
    dtype, shape and bytes -- `experiment.batch_digest`, to show arms saw the same data."""
    h = hashlib.sha256()
    for key in sorted(batch):
        value = batch[key]
        if torch.is_tensor(value):
            t = value.detach().cpu().contiguous()
            h.update(f"{key}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype == torch.bool
                     else t.numpy().tobytes())
    with open(path, "a") as f:
        f.write(f"{step} {micro} {h.hexdigest()}\n")


def _improved(value, best, mode):
    """Whether `value` beats `best` under `best_mode` (configs/base.yaml)."""
    return value > best if mode == "max" else value < best


class DeviceBatches:
    """One epoch of `sample_batch(batch_size)` draws from a source that gathers its own
    batches (datasets/replay.py): as many as a DataLoader with drop_last would yield, moved
    to the model's `device` (a no-op when the source already gathers there)."""

    def __init__(self, source, batch_size, device):
        self.source, self.batch_size, self.device = source, int(batch_size), device

    def __len__(self):
        return max(1, len(self.source) // self.batch_size)

    def __iter__(self):
        for _ in range(len(self)):
            batch = self.source.sample_batch(self.batch_size)
            yield {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}


class TrainingMixin:
    """Supplies the `training` task: a thin Accelerate loop (DDP + mixed precision) with
    wandb logging and checkpointing. Mix into an experiment that should train. Reads the
    algorithm/dataset/paths from the BaseExperiment it is composed with. The wandb run
    itself is opened/closed by main.py around all tasks, not here.
    """

    def training(self):
        exp = self.cfg
        acc = Accelerator(mixed_precision=exp.mixed_precision)
        self._build_algo()

        self.algo.set_gradient_checkpointing(exp.get("gradient_checkpointing", False))

        # finetuning: another run's weights and norm stats, with a fresh optimizer and step
        # counter, unlike `load=`, which resumes those too
        init_from = exp.get("init_from", None)
        if init_from and not self.ckpt_path:
            loaded, kept = load_pretrained_weights(self.algo, init_from)
            acc.print(f"init_from {init_from}: loaded {loaded}; kept init {kept}")

        opt = build_optimizer(self.algo.optim_params(lr=float(exp.optimizer.lr)), exp.optimizer)
        start_step, train_state = (load_checkpoint(self.algo, opt, self.ckpt_path, with_state=True)
                                   if self.ckpt_path else (0, {}))
        # `reset_optimizer` drops the checkpoint's moments and ramps the LR back up. A
        # checkpoint from a run whose gradients had died carries moments that are all zero
        # in the mean and decayed in the variance: resuming on them makes the first updates
        # several times too large, so such a checkpoint is reset whatever the config says
        reset_moments = bool(exp.get("reset_optimizer", False)) and start_step > 0
        if start_step and not reset_moments and stale_moments(opt):
            acc.print("WARNING: every first moment in this checkpoint's optimizer is exactly "
                      "zero, the mark of a run whose gradients had stopped: dropping the "
                      "optimizer state and re-warming the LR")
            reset_moments = True
        if train_state.get("config_yaml") and self.root_cfg.get("algorithm") is not None:
            # the frozen-encoder `weights: checkpoint` marker is how loaders skip fetching
            # pretrained weights the checkpoint already holds, not a model difference
            changed = [d for d in config_differences(train_state["config_yaml"], "algorithm",
                                                     self.root_cfg.algorithm)
                       if not d[0].endswith(".weights")]
            if changed:
                acc.print(f"WARNING: this run's algorithm config differs from the checkpoint's "
                          f"in {len(changed)} key(s); the weights load into a model built from "
                          f"this run's config: "
                          + "; ".join(f"{k}: {a!r} -> {b!r}" for k, a, b in changed[:12]))
        if reset_moments:
            acc.print(f"optimizer state dropped; the LR re-warms from step {start_step} over "
                      f"{exp.get('lr_warmup_steps', 0)} steps")
            opt.state.clear()

        # a model already carrying norm_stats was filled from a checkpoint: reuse them, or
        # the run drifts from what those weights were trained on
        recompute_stats = exp.get("recompute_norm_stats", False)
        reuse_stats = None if recompute_stats else getattr(self.algo, "norm_stats", None)
        self._build_training_dataset(acc, reuse_stats)

        if acc.is_main_process:
            log_model_summary(self.algo)

        model, opt = acc.prepare(self.algo, opt)
        batch_size = exp.batch_size
        effective_batch = exp.get("effective_batch", None)
        if str(batch_size) == "auto":
            batch_size = self._calibrate_batch_size(acc, model, opt, exp)
            if effective_batch:
                per_rank = max(1, math.ceil(int(effective_batch) / acc.num_processes))
                batch_size = self._fit_micro_batch(batch_size, per_rank)
        accum_steps = self._accumulation_steps(acc, batch_size, effective_batch)

        num_workers = exp.get("num_workers", 0)
        data_seed = exp.get("data_seed", self.root_cfg.get("seed"))
        replay = hasattr(self.dataset, "sample_batch")

        def epoch_loader(epoch):
            """The loader for one pass over the data. Its shuffle order and its workers'
            base seed come from a generator seeded by (`data_seed`, epoch) alone, not the
            global RNG, which weight init consumes by an architecture-dependent amount: two
            arms with one `data_seed` (default: the run seed) draw identical batches, and a
            resume rebuilds the very epoch it stopped in. Workers start fresh each epoch, so
            a dataset that draws from its worker's seed (the mixture) draws anew each pass
            instead of repeating one worker's draws for an index forever."""
            if replay:
                # an in-memory source (datasets/replay.py) gathers batches on its own device
                return DeviceBatches(self.dataset, batch_size, acc.device)
            generator = None
            if data_seed is not None:
                generator = torch.Generator().manual_seed(int(data_seed) + 1_000_003 * epoch)
            return acc.prepare(DataLoader(
                self.dataset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=num_workers,
                pin_memory=exp.get("pin_memory", False),
                persistent_workers=False,
                generator=generator,
            ))

        loader = epoch_loader(0)
        batches_per_epoch = max(1, len(loader))
        # where the data stood: the micro-batches drawn so far, so a resume carries on in
        # the same epoch at the same batch instead of replaying the first one
        micro_total = int(train_state.get("micro", start_step * accum_steps))
        epoch, skip_batches = divmod(micro_total, batches_per_epoch)
        if epoch != 0:
            loader = None
        # samples drawn per optimizer step across every rank; a resume restarts the count
        # from its step, which assumes the batch geometry it trained with
        samples_per_step = batch_size * accum_steps * acc.num_processes
        dataset_size = len(self.dataset)
        acc.print(f"dataset: {dataset_size} samples, {samples_per_step} per step, "
                  f"{dataset_size / samples_per_step:.1f} steps per epoch")
        total_steps = exp.max_steps
        sched = build_lr_scheduler(opt, exp.get("lr_warmup_steps", 0), total_steps,
                                   exp.get("lr_schedule", "cosine"),
                                   rewarm_from=start_step if reset_moments else None)
        # on resume the scheduler is fresh while the optimizer state is not: fast-forward
        # it, or the LR re-enters warmup at the resume point
        for _ in range(start_step):
            sched.step()
        ema_decay = exp.get("ema_decay", None)
        ema = EMA(acc.unwrap_model(model), decay=ema_decay) if ema_decay else None

        guard_cfg = dict(exp.get("step_guard") or {})
        guard = StepGuard(getattr(acc, "scaler", None),
                          dump_dir=Path(self.output_dir) / "nonfinite", **guard_cfg)
        guard.load_state_dict(train_state.get("guard", {}))
        if guard.scale() is not None:
            acc.print(f"fp16 loss scale {guard.scale():g} (floor {guard.min_scale:g})")
        # the largest module output on each logged batch: the early warning of an fp16
        # overflow, which shows as a creep toward 65504 long before the first inf
        peaks = ActivationPeaks(acc.unwrap_model(model), dtypes=(
            (torch.float16,) if acc.mixed_precision == "fp16" else None))

        save_every = exp.get("save_every", 0)
        eval_every = exp.get("eval_every", 0)
        save_intermittent = exp.get("save_intermittent", False)
        ckpt_dir = run_ckpt_dir(fallback=self.output_dir)

        best_key = self.root_cfg.get("best_metric", None)
        best_key = best_key.removeprefix("eval/") if best_key else None
        best_mode = self.root_cfg.get("best_mode", "min")
        if best_key and best_mode not in ("min", "max"):
            raise ValueError(f"best_mode must be 'min' or 'max', got '{best_mode}'")
        # a resume must not call its first eval a new best just because the loop's state
        # is gone; the reattached wandb run's summary carries the score across
        resumed_best = best_key is not None and best_key == read_summary("best/metric")
        best_value = read_summary("best/value") if resumed_best else None
        best_step = read_summary("best/step") if resumed_best else None

        def checkpoint(current_step, best=False):
            algo = acc.unwrap_model(model)
            # `copy_to` writes the EMA weights into the live tensors the optimizer still
            # holds, so without this stash every save rewinds training to the lagged average
            backup = None
            if ema is not None:
                backup = copy.deepcopy(algo.state_dict())
                ema.copy_to(algo)
            algo.norm_stats = getattr(self.algo, "norm_stats", None)
            algo.norm_method = getattr(self.algo, "norm_method", None)
            try:
                save_checkpoint(algo, opt, ckpt_dir, current_step,
                                save_intermittent=save_intermittent, best=best,
                                config=self.root_cfg, train_state=train_state_now())
            finally:
                if backup is not None:
                    algo.load_state_dict(backup)

        def train_state_now():
            # a window cut short (a signal mid-accumulation) restarts from its first
            # micro-batch: its gradients were never applied
            return {"guard": guard.state_dict(), "micro": micro_total - micro,
                    "epoch": epoch}

        micro = 0
        if acc.is_main_process:
            def _on_signal(signum, frame):
                # a second signal mid-save (Slurm repeats SIGTERM, dataloader workers
                # die) would re-enter here and restart the save over the one in flight
                for sig in (signal.SIGTERM, signal.SIGINT):
                    signal.signal(sig, signal.SIG_IGN)
                acc.print(f"received signal {signum}: saving checkpoint before exit")
                checkpoint(step)
                raise SystemExit(128 + signum)
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, _on_signal)

        step = start_step
        loss_ema = None
        ema_beta = exp.get("loss_ema_beta", 0.98)
        done = step >= total_steps
        # `step` counts optimizer steps, not micro-batches: max_steps and the schedulers
        # are in units of weight updates. `micro` counts the micro-batches of the window
        # being accumulated
        micro = 0
        window = {}
        data_time = compute_time = aug_time = 0.0
        t_last = time.perf_counter()
        digest_path = exp.get("batch_digest")
        while not done:
            if loader is None:
                loader = epoch_loader(epoch)
            if skip_batches and not replay:
                acc.print(f"resuming epoch {epoch} at batch {skip_batches} of {batches_per_epoch}")
                loader = acc.skip_first_batches(loader, skip_batches)
            skip_batches = 0
            for batch in loader:
                t_batch = time.perf_counter()
                data_time += t_batch - t_last
                micro_total += 1
                if digest_path and acc.is_main_process:
                    _append_digest(digest_path, step, micro, batch)
                if self._batch_augmenter is not None:
                    batch = self._batch_augmenter.apply_batch(batch)
                    # async on CUDA, so this is launch time; the kernels' cost lands in
                    # `compute` at the next sync
                    t_aug = time.perf_counter()
                    aug_time += t_aug - t_batch
                    t_batch = t_aug
                micro += 1
                last_micro = micro == accum_steps
                if micro == 1 and step % exp.log_every == 0:
                    peaks.arm()
                sync = nullcontext() if last_micro else acc.no_sync(model)
                with sync:
                    # `model.loss` calls `self.predictor(...)` etc rather than
                    # `self(...)`/`self.forward(...)`, so accelerate's forward-patching
                    # mixed precision (installed by `acc.prepare`) never sees this call --
                    # it only wraps the exact `.forward` of the object passed to
                    # `prepare()`, not a method that dispatches to nested submodules.
                    # Applying autocast explicitly here is accelerate's documented
                    # workaround for a custom loop that doesn't invoke `model(...)`
                    # directly (see `Accelerator.autocast`); a `nullcontext` when
                    # `mixed_precision: no`, so this is a no-op for existing fp32 runs.
                    with acc.autocast():
                        out = model.loss(batch)
                    peaks.disarm()
                    finite = guard.finite(out["loss"])
                    if acc.num_processes > 1:
                        # every rank refuses together, or DDP waits forever on the
                        # all-reduce of the ranks that went on to backward
                        flag = torch.tensor(0.0 if finite else 1.0, device=acc.device)
                        finite = bool(acc.reduce(flag, reduction="sum").item() == 0)
                    if finite:
                        acc.backward(out["loss"] / accum_steps)
                if not finite:
                    # refused before backward: a NaN loss is not overflow, and handed to
                    # the fp16 scaler it would halve the loss scale for nothing. The whole
                    # window goes, the gradients of its earlier micro-batches included
                    if acc.is_main_process:
                        algo = acc.unwrap_model(model)
                        kept = guard.dump(step, micro_total, batch, out,
                                          rerun_fp32=lambda: algo.loss(batch))
                        terms = {k: f"{float(v):.4g}" for k, v in out.items()
                                 if torch.is_tensor(v) and v.dim() == 0}
                        acc.print(f"step {step}  non-finite loss, batch refused {terms}"
                                  + (f"; kept in {kept}" if kept else ""))
                    opt.zero_grad()
                    window = {}
                    micro = 0
                    guard.refuse_loss(step)
                    t_last = time.perf_counter()
                    compute_time += t_last - t_batch
                    continue
                for k, v in out.items():
                    if k == "loss" or k.startswith(("loss/", "var/")):
                        window[k] = window.get(k, 0.0) + v.item() / accum_steps
                if last_micro:
                    micro = 0
                    # clip_grad_norm_ unscales first, so the norm is the true one; with no
                    # clip configured it still measures (an infinite max clips nothing)
                    max_norm = float(exp.grad_clip) if exp.get("grad_clip") else float("inf")
                    grad_norm = acc.clip_grad_norm_(model.parameters(), max_norm)
                    if getattr(acc, "scaler", None) is None and not torch.isfinite(grad_norm):
                        # no scaler to catch it: a non-finite update would poison the weights
                        skipped = True
                    else:
                        opt.step()
                        skipped = (bool(opt.step_was_skipped)
                                   if getattr(acc, "scaler", None) is not None else False)
                    sched.step()
                    opt.zero_grad()
                    if not skipped:
                        acc.unwrap_model(model).after_step()
                        if ema is not None:
                            ema.update(acc.unwrap_model(model))
                    guard.after_step(step, grad_norm, skipped)
                t_last = time.perf_counter()
                compute_time += t_last - t_batch
                if not last_micro:
                    continue
                loss_val = window["loss"]
                # a non-finite loss is an fp16 overflow the grad scaler skips; folding it in
                # would leave the smoothed loss nan for the rest of the run
                if loss_ema is None or not math.isfinite(loss_ema):
                    loss_ema = loss_val
                elif math.isfinite(loss_val):
                    loss_ema = ema_beta * loss_ema + (1 - ema_beta) * loss_val
                samples_seen = (step + 1) * samples_per_step
                epoch_frac = samples_seen / dataset_size
                if step % exp.log_every == 0:
                    gm = guard.metrics()
                    top = peaks.take()
                    if top:
                        gm["train/activation_peak"] = top[0][1]
                        if acc.mixed_precision == "fp16" and top[0][1] > FP16_MAX / 2:
                            acc.print(f"WARNING step {step}: module outputs within 2x of the fp16 "
                                      f"limit ({FP16_MAX:g}): "
                                      + ", ".join(f"{n} {v:.0f}" for n, v in top))
                    acc.print(f"step {step}  samples {samples_seen}  epoch {epoch_frac:.3f}"
                              f"  loss {loss_val:.4f}  ema {loss_ema:.4f}"
                              + (f"  gnorm {gm['train/grad_norm']:.3g}" if "train/grad_norm" in gm else "")
                              + (f"  scale {gm['train/loss_scale']:g}" if "train/loss_scale" in gm else "")
                              + (f"  act {top[0][1]:.3g} ({top[0][0]})" if top else "")
                              + f"  data {data_time:.3f}s  compute {compute_time:.3f}s"
                              + (f"  aug {aug_time:.3f}s" if self._batch_augmenter is not None else ""))
                    if acc.is_main_process:
                        stream_metrics = {
                            f"train/{k}": v for k, v in window.items()
                            if k.startswith(("loss/", "var/"))
                        }
                        log_metrics(
                            {"train/loss": loss_val, "train/loss_ema": loss_ema,
                             "train/lr": sched.get_last_lr()[0],
                             "train/data_time": data_time, "train/compute_time": compute_time,
                             "train/aug_time": aug_time, "train/samples_seen": samples_seen,
                             "train/epoch": epoch_frac, **gm, **stream_metrics},
                            step=step,
                        )
                window = {}
                data_time = compute_time = aug_time = 0.0
                step += 1
                if acc.is_main_process and save_every and step % save_every == 0:
                    checkpoint(step)
                if acc.is_main_process and eval_every and step % eval_every == 0:
                    acc.print(f"step {step}  eval starting")
                    # an eval that dies must not take the rest of the run with it, nor the
                    # arms after it under a multirun
                    try:
                        result = self._eval_during_training(acc.unwrap_model(model), ema, step)
                    except Exception:
                        import traceback
                        acc.print(f"step {step}  EVAL FAILED -- training continues:")
                        acc.print(traceback.format_exc())
                        log_metrics({"eval/failed": 1.0}, step=step)
                        result = None
                    if result is None:
                        pass
                    elif best_key and best_key not in result.metrics:
                        acc.print(f"best_metric '{best_key}' is not reported by this eval "
                                  f"(it has {', '.join(sorted(result.metrics))}); "
                                  f"no best checkpoint will be saved")
                        best_key = None
                    value = (result.metrics.get(best_key)
                             if result is not None and best_key else None)
                    if value is not None and (best_value is None
                                              or _improved(value, best_value, best_mode)):
                        best_value, best_step = value, step
                        acc.print(f"step {step}  new best {best_key} {value:.5f}")
                        checkpoint(step, best=True)
                        update_summary({"best/metric": best_key, "best/value": value,
                                        "best/step": step})
                    # at every eval, not only on a new best, so a plateau shows as a flat
                    # best/step and a growing best/steps_since
                    if value is not None:
                        log_metrics({f"best/{best_key}": best_value, "best/step": best_step,
                                     "best/steps_since": step - (best_step or step)}, step=step)
                if step >= total_steps:
                    done = True
                    break
                t_last = time.perf_counter()
            if not done:
                epoch += 1
                loader = None

        if acc.is_main_process:
            self.algo = acc.unwrap_model(model)
            if ema is not None:
                ema.copy_to(self.algo)
            self._trained = True
            save_checkpoint(self.algo, opt, ckpt_dir, step,
                            save_intermittent=save_intermittent, config=self.root_cfg,
                            final=True, train_state=train_state_now())

    def cache(self):
        """Build the encoding cache and stop, without training anything.

            python main.py run=<any arm> +name=build_cache experiment.tasks=[cache]

        A cache is identified by its contents, so any arm whose frozen-encoder output is
        identical resolves to the same directory: any one of a sweep builds it for the rest.
        """
        acc = Accelerator(mixed_precision=self.cfg.mixed_precision)
        self._build_algo()
        if not self.root_cfg.get("cache_encodings"):
            raise ValueError(
                "the `cache` task builds the encoding cache, but `cache_encodings` is not "
                "set on this config, so there is nothing to build."
            )
        self._build_training_dataset(acc, getattr(self.algo, "norm_stats", None))

    def _build_training_dataset(self, acc, reuse_stats):
        """The training dataset, plus the encoding cache when one is configured."""
        cache_cfg = self.root_cfg.get("cache_encodings")
        cache_streams = {}
        if cache_cfg:
            cache_streams = getattr(self.algo, "cacheable_streams", dict)()
            if not cache_streams:
                raise ValueError(
                    "cache_encodings is set but the algorithm has no cacheable stream "
                    "(an encoder chain rooted in a frozen encoder over one visual field)"
                )
        cache_fields = {i["field"] for i in cache_streams.values()}
        pixel_needed = getattr(self.algo, "raw_pixel_fields", set)() if cache_cfg else set()
        # where `dataset.augment` runs: `workers` wraps the source (each DataLoader worker
        # augments its items on the CPU), `device` applies the same Augmenter per sample
        # to every micro-batch after it lands on the accelerator (see the train loop)
        augment_on = self.cfg.get("augment_on")
        if augment_on not in ("device", "workers"):
            raise ValueError(
                f"experiment.augment_on must be 'device' or 'workers', got {augment_on!r}"
            )
        dataset_kwargs = {
            "augment": augment_on == "workers",
            "subsample": self.root_cfg.get("subsample_streams"),
            "cache_fields": sorted(cache_fields) or None,
            "cache_draws": int(cache_cfg.get("augmentation_draws", 1)) if cache_cfg else 1,
            "keep_pixels": sorted(cache_fields & pixel_needed) or None,
        }
        # rank 0 builds first so the download and norm-stats pass happen once; the other
        # ranks block in the broadcast below, which doubles as the barrier
        if acc.is_main_process:
            self.dataset = build_dataset(self.root_cfg.dataset,
                                         norm_stats_override=reuse_stats, split="train",
                                         **dataset_kwargs)
        if acc.num_processes > 1:
            payload = [getattr(self.dataset, "stats", None)] if acc.is_main_process else [None]
            broadcast_object_list(payload, from_process=0)
            if not acc.is_main_process:
                self.dataset = build_dataset(self.root_cfg.dataset,
                                             norm_stats_override=payload[0], split="train",
                                             **dataset_kwargs)
        self._check_modalities()
        if hasattr(self.dataset, "stats"):
            self.algo.norm_stats = self.dataset.stats
        if hasattr(self.dataset, "method"):
            self.algo.norm_method = self.dataset.method

        self._batch_augmenter = None
        aug_cfg = self.root_cfg.dataset.get("augment")
        if augment_on == "device" and aug_cfg and aug_cfg.get("streams"):
            from ...datasets import live_fields
            from ...utils.augment import Augmenter, live_augment_streams

            source = self.dataset
            while hasattr(source, "dataset"):
                source = source.dataset
            streams = live_augment_streams(aug_cfg["streams"],
                                           live_fields(source) - cache_fields)
            if streams:
                seed = aug_cfg.get("seed")
                # ranks must not replay one another's draws
                seed = None if seed is None else int(seed) + acc.process_index
                self._batch_augmenter = Augmenter(streams, seed=seed)
                acc.print(f"augmentation on {acc.device.type} per micro-batch: "
                          f"{ {p: sorted(o) for p, o in streams.items()} }")

        if cache_cfg:
            # must run before acc.prepare / batch calibration, so `batch_size: auto` probes
            # the cached-mode step and lands on the batch the run will train with
            self._setup_encoding_cache(acc, cache_cfg, cache_streams)
        if self.root_cfg.dataset.get("frame_keys"):
            self._setup_frame_caches(acc)

    def _setup_frame_caches(self, acc):
        """Build (once) and attach the frame cache of every encoder that reads a dataset
        `frame_keys:` field: each frame of the field, across the whole dataset, encoded by
        that frozen frame-local encoder (utils/frame_cache.py). Held-out batches carry frame
        keys too, so the one cache serves validation as well."""
        import torch

        from ...datasets import build_dataset
        from ...utils import frame_cache as fc
        from ...utils.spec import spec_fields

        keys = set(self.root_cfg.dataset.frame_keys)
        algo = self.algo
        entries = {**dict(algo.conditioning), **dict(algo.predict_spec), **algo._parts}
        by_encoder = {}
        for name, spec in entries.items():
            if "parts" in spec or not spec.get("encoder"):
                continue
            root = algo._encoder_chains[spec["encoder"]][0]
            for field in spec_fields(name, spec):
                if field in keys:
                    by_encoder.setdefault(root, set()).add(field)
        unread = keys - set().union(*by_encoder.values()) if by_encoder else keys
        if unread:
            raise ValueError(f"frame_keys {sorted(unread)} are read by no encoder")
        whole = build_dataset(self.root_cfg.dataset, augment=False, split=None)
        while hasattr(whole, "dataset"):
            whole = whole.dataset
        dcfg = self.root_cfg.dataset
        dataset_id = {"repo_id": dcfg.get("repo_id"), "root": dcfg.get("root"), "frames": whole.frame_count()}
        enc_cfgs = self.root_cfg.algorithm.encoders
        base = Path(dcfg.get("frame_cache_dir") or fc.DEFAULT_ROOT)
        for name, fields in by_encoder.items():
            encoder = algo.encoders[name]
            if not hasattr(encoder, "lookup"):
                raise ValueError(f"encoder '{name}' reads frame keys {sorted(fields)} but cannot "
                                 f"serve them from a frame cache (type {type(encoder).__name__})")
            spec = OmegaConf.to_container(enc_cfgs[name], resolve=True)
            directory = base / fc.fingerprint(dataset_id, spec, fields)
            if not fc.FrameCache.exists(directory):
                acc.print(f"frame cache: building {directory} for {sorted(fields)} "
                          f"({dataset_id['frames']} frames each)")
                encoder.to(acc.device).eval()
                dtype = torch.float16 if acc.mixed_precision == "fp16" else None

                @torch.no_grad()
                def encode(x, encoder=encoder):
                    with torch.autocast(acc.device.type, dtype=dtype, enabled=dtype is not None):
                        z = encoder(x.to(acc.device).unsqueeze(1))
                    return z.reshape(x.shape[0], -1, z.shape[-1])

                fc.build(directory, sorted(fields), dataset_id["frames"], whole.iter_frames, encode,
                         {"dataset": dataset_id, "encoder": spec}, log=acc.print)
            encoder.frame_cache = fc.FrameCache(directory)
            acc.print(f"frame cache: '{name}' serves {sorted(fields)} from {directory}")

    def _setup_encoding_cache(self, acc, cache_cfg, streams_info):
        """Load or precompute the frozen-encoder cache and attach it to the algorithm.

        Multi-rank builds split the episodes: each rank writes a shard directory, rank 0
        concatenates them in rank order (shards are contiguous slices of the key-sorted
        arrays), and every rank then loads the whole assembled cache.
        """
        import tempfile
        from pathlib import Path

        from ...utils.enc_cache import (EncodingCache, assemble_shards,
                                        build_encoding_cache, cache_fingerprint)

        source = self.dataset
        while hasattr(source, "dataset"):
            source = source.dataset

        draws = int(cache_cfg.get("augmentation_draws", 1))
        store_on = cache_cfg.get("store_on", "auto")
        fingerprint = cache_fingerprint(
            streams_info,
            self.root_cfg.algorithm.get("encoders"),
            self.root_cfg.dataset.get("augment"),
            source._anchor_stride,
            draws,
            {
                "repo_id": self.root_cfg.dataset.get("repo_id"),
                "revision": self.root_cfg.dataset.get("revision"),
                "episodes": source._episodes,
                "image_size": self.root_cfg.dataset.get("image_size"),
            },
        )
        base = cache_cfg.get("disk_path") or Path(tempfile.gettempdir()) / "thesis-enc-cache"
        directory = EncodingCache.cache_dir(base, fingerprint)

        if (directory / "manifest.json").exists():
            acc.print(f"encoding cache: loading {directory} (store_on={store_on})")
            cache = EncodingCache.load(directory, fingerprint, store_on)
        else:
            acc.print(f"encoding cache: building {directory} "
                      f"(K={draws}, {len(streams_info)} streams, "
                      f"{acc.num_processes} rank(s))")
            world = acc.num_processes
            build_dir = directory if world == 1 else directory / f"shard{acc.process_index}"
            cache = build_encoding_cache(
                source, self.algo, streams_info,
                self.root_cfg.dataset.get("augment"),
                draws=draws, store_on=store_on, directory=build_dir,
                fingerprint=fingerprint, device=acc.device,
                encode_batch=cache_cfg.get("encode_batch", "auto"),
                amp_dtype=_AMP_DTYPE[acc.mixed_precision],
                decode_workers=int(cache_cfg.get("decode_workers", 8)),
                rank=acc.process_index, world=world, log=acc.print,
            )
            cache.save(build_dir)
            if world > 1:
                acc.wait_for_everyone()
                if acc.is_main_process:
                    assemble_shards(directory, world)
                acc.wait_for_everyone()
                cache = EncodingCache.load(directory, fingerprint, store_on)
        self.algo.attach_encoding_cache(cache)

    @staticmethod
    def _fit_micro_batch(safe_batch, per_rank_target):
        """Feed the per-rank target in the fewest accumulation windows the safe batch
        allows, then shrink the micro-batch so the windows land on the target instead
        of overshooting it: safe 120, target 256 -> 3 windows of 86 (= 258), not
        3 windows of the full 120 (= 360)."""
        if safe_batch >= per_rank_target:
            return per_rank_target
        windows = math.ceil(per_rank_target / safe_batch)
        return math.ceil(per_rank_target / windows)

    @staticmethod
    def _accumulation_steps(acc, batch_size, effective_batch):
        """`experiment.effective_batch: N`: how many micro-batches to accumulate before
        stepping the optimizer, so one update sees >= N samples regardless of what fits in
        VRAM (`batch_size: auto`) or how many ranks are running. Unset means one update per
        micro-batch.
        """
        per_micro = batch_size * acc.num_processes
        if not effective_batch:
            return 1
        steps = max(1, math.ceil(int(effective_batch) / per_micro))
        acc.print(
            f"effective batch {per_micro * steps} = {batch_size} x {steps} accum"
            f" x {acc.num_processes} rank(s), target {effective_batch}"
        )
        if steps == 1 and per_micro > int(effective_batch):
            acc.print(
                f"warning: batch_size {batch_size} already exceeds effective_batch "
                f"{effective_batch}; no accumulation applied"
            )
        return steps

    def _calibrate_batch_size(self, acc, model, opt, exp):
        """`experiment.batch_size: auto`: probe the largest per-device batch size by
        running full train steps on one repeated dataset sample, binary-searching against
        `vram_target_fraction` (default 0.85) of device memory. Model and optimizer state
        are snapshotted to CPU and restored afterwards, so the probe steps never leak
        into training; with DDP every rank probes and the minimum wins.
        """
        import torch
        from torch.utils.data import default_collate

        from ...utils.auto_batch import find_max_batch_size

        def to_cpu(obj):
            if torch.is_tensor(obj):
                return obj.detach().to("cpu", copy=True)
            if isinstance(obj, dict):
                return {k: to_cpu(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [to_cpu(v) for v in obj]
            return obj

        unwrapped = acc.unwrap_model(model)
        model_state = to_cpu(unwrapped.state_dict())
        opt_state = to_cpu(opt.state_dict())
        sample = self.dataset[0]

        def step_fn(batch_size):
            batch = default_collate([sample] * batch_size)
            batch = {
                k: v.to(acc.device) if torch.is_tensor(v) else v for k, v in batch.items()
            }
            if self._batch_augmenter is not None:
                batch = self._batch_augmenter.apply_batch(batch)
            # must match the real step's precision (see the training loop's own
            # `acc.autocast()`), or this probes fp32's larger footprint and picks a
            # batch smaller than what mixed precision can actually fit
            with acc.autocast():
                out = model.loss(batch)
            acc.backward(out["loss"])
            opt.step()
            opt.zero_grad()

        acc.print("calibrating batch size...")
        effective = exp.get("effective_batch", None)
        batch_size = find_max_batch_size(
            step_fn,
            target_fraction=exp.get("vram_target_fraction", 0.85),
            device=acc.device,
            log=acc.print,
            target_cap=math.ceil(int(effective) / acc.num_processes) if effective else None,
            fit_threshold=exp.get("vram_fit_threshold", 0.15),
            min_fit_points=exp.get("vram_min_fit_points", 4),
        )
        if acc.num_processes > 1:
            gathered = acc.gather(torch.tensor([batch_size], device=acc.device))
            batch_size = int(gathered.min().item())

        unwrapped.load_state_dict(model_state)
        opt.load_state_dict(opt_state)
        opt.zero_grad()
        batch_size = min(batch_size, len(self.dataset))
        acc.print(f"auto batch size: {batch_size}")
        return batch_size

    def _eval_during_training(self, model, ema, step):
        """Run the configured eval on the current weights mid-training and log to wandb, and
        return the EvalResult so the caller can score it for best-checkpoint selection. EMA
        weights are what get evaluated (same as validation/checkpoint); training weights
        are stashed and restored so the run continues unperturbed.
        """
        model.norm_stats = getattr(self.algo, "norm_stats", None)
        model.norm_method = getattr(self.algo, "norm_method", None)
        backup = None
        if ema is not None:
            backup = copy.deepcopy(model.state_dict())
            ema.copy_to(model)
        was_training = model.training
        # the training step's cached activations would otherwise sit beside everything the
        # eval allocates (a planner's rollouts, a simulator), on a card the two must share
        _release_cuda_cache()
        try:
            result = self.eval_backend().run(model)
            log_eval(result, step=step)
            return result
        finally:
            if backup is not None:
                model.load_state_dict(backup)
            model.train(was_training)
            _release_cuda_cache()
