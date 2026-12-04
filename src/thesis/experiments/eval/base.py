from dataclasses import dataclass, field


@dataclass
class EvalResult:
    """The eval contract. Backends return this plain object and never touch wandb, so
    control loops never block on network I/O. utils/wandb.py is what wraps it for logging.
    """

    metrics: dict
    videos: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)
    episodes: list = field(default_factory=list)


class EvalMixin:
    """Supplies the `validation` task: run this backend's eval environment on the model and
    log the EvalResult. Mix into any experiment that should be evaluated, including
    eval-only ones (no training task). If the model was not trained in this run, the
    requested checkpoint is loaded first.
    """

    def eval_backend(self):
        """This run's eval backend, built once: an eval repeated during training and the
        final validation share its environment (a goal env, a simulator scene)."""
        if getattr(self, "_eval_backend", None) is None:
            from . import build_eval

            self._eval_backend = build_eval(self.root_cfg.eval)
        return self._eval_backend

    def close_eval(self):
        backend, self._eval_backend = getattr(self, "_eval_backend", None), None
        if backend is not None and hasattr(backend, "close"):
            backend.close()

    def validation(self):
        from ...utils.wandb import log_eval

        eval_cfg = self.root_cfg.eval
        model, step = None, None
        actor = eval_cfg.get("actor") or {}
        if actor.get("type", "model") != "model":
            pass  # a scripted expert or a teleoperator acts: there is no model to build
        elif eval_cfg.get("server"):
            # remote inference: the server holds the model, so this box builds nothing and
            # owes the server only the name of the run to serve
            self._name_remote_run(eval_cfg)
        else:
            from accelerate import Accelerator

            from ...utils.checkpoint import load_checkpoint

            model = self._build_algo()
            if not self._trained and self.ckpt_path is not None:
                step = load_checkpoint(model, None, self.ckpt_path)
                # eval-only runs build and load on CPU, unlike a model the training loop
                # prepared, so move it or the whole eval runs on CPU
                model = Accelerator().prepare(model)

        backend = self.eval_backend()
        try:
            result = backend.run(model)
        finally:
            self.close_eval()
        # under remote inference the served checkpoint's step is known only once the
        # server answers the handshake
        step = step if step is not None else getattr(backend, "checkpoint_step", None)
        log_eval(result, step=step)
        # main.py reads these back for the post-hoc summary write-back (load= + eval-only)
        self.last_eval_result, self.last_eval_step = result, step

    def rollout(self):
        """The `validation` task under the name a session without a model reads better as:
        recording demonstrations, or running a scripted expert."""
        self.validation()

    def _name_remote_run(self, eval_cfg):
        """Fill in `eval.run` from `load=` when it wasn't set explicitly. A bare run id is
        qualified with this config's wandb entity/project, the same path main.py resolves
        checkpoints through.
        """
        from omegaconf import open_dict

        run = eval_cfg.get("run") or self.root_cfg.get("load")
        if run and "/" not in str(run):
            wandb_cfg = self.root_cfg.wandb
            run = f"{wandb_cfg.entity}/{wandb_cfg.project}/{run}"
        with open_dict(eval_cfg):
            eval_cfg.run = run
