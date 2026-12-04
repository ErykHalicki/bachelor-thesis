from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.omegaconf import open_dict

from ..algorithms import build_algorithm
from ..datasets import build_dataset
from ..utils.spec import expand_spec, spec_fields


class BaseExperiment:
    """Orchestration scaffolding shared by every experiment. Holds the config + output
    paths, builds the algorithm/dataset through the lazy factories, and dispatches string
    `tasks` to methods via exec_task.

    Task methods (training, validation, ...) are supplied by mixins, so an experiment only
    implements the tasks it actually needs: a train+eval run mixes both, an eval-only
    robotics run mixes just the eval task.

    The registry, `_name` dispatch, and exec_task/tasks flow are adapted from Boyuan Chen's
    research template (https://github.com/buoyancy99/research-template, MIT).
    """

    def __init__(self, root_cfg, output_dir, ckpt_path=None):
        self.root_cfg = root_cfg
        self.cfg = root_cfg.experiment
        self.output_dir = Path(output_dir)
        self.ckpt_path = Path(ckpt_path) if ckpt_path else None
        self.algo = None
        self.dataset = None
        self._trained = False

    def _build_algo(self):
        """The algorithm, started from `experiment.init_from` when set: a finished run (a
        wandb run id, or a local .pt) whose weights fill every parameter the two share by
        name, plus the normalization stats they trained under. For a run id, that run's
        STORED algorithm config is the base and this config's `algorithm:` is merged on top
        as a delta, so write only what changes (a probe's decoder, `trainable:` and losses);
        a .pt carries no config, so there the composed one stands. A resume ignores it: the
        checkpoint carries its own copy of every weight."""
        if self.algo is None:
            # before the dataset, which interpolates the spec to pick columns and rows
            self._inherit_algorithm()
            self.algo = build_algorithm(self.root_cfg.algorithm)
            self._init_weights(self.algo)
        return self.algo

    def _build_dataset(self):
        if self.dataset is None:
            # the training task builds its own augmented source; this one only has to
            # answer what modalities exist
            self.dataset = build_dataset(self.root_cfg.dataset, augment=False)
        return self.dataset

    def _check_modalities(self):
        def fields(group, *others):
            # list form: entries are the batch fields themselves; dict form: each entry
            # reads the field(s) named by `from` (default: the entry name), except the
            # heads a loss scores with no data target
            if hasattr(group, "items"):
                return {f for name, spec in expand_spec(group, *others).items()
                        if spec.get("type") not in ("value", "gaussian")
                        for f in spec_fields(name, spec)}
            return set(group)

        algo = self.root_cfg.algorithm
        required = fields(algo.conditioning) | fields(algo.predict, algo.conditioning)
        missing = required - set(self._build_dataset().provided_modalities)
        if missing:
            raise ValueError(
                f"dataset (backend={self.root_cfg.dataset.backend}) lacks modalities "
                f"required by algorithm: {sorted(missing)}"
            )

    def exec_task(self, task):
        """Run one stage named by string. Each task is a method the experiment's mixins
        provide; a declared task with no method is a clean error, so composing a subset
        of tasks is safe.
        """
        if hasattr(self, task) and callable(getattr(self, task)):
            print(f"Executing task: {task} out of {list(self.cfg.get('tasks', [task]))}")
            getattr(self, task)()
        else:
            raise ValueError(
                f"task '{task}' not defined for {self.__class__.__name__} or is not callable."
            )

    def _source_run(self):
        """`<entity>/<project>/<run>` for the probed run, or None when there is none to
        name (no `init_from`, a local checkpoint, or a resume that supersedes it).
        """
        from ..utils.ckpt_utils import is_run_id, split_alias

        ref = self.cfg.get("init_from")
        if not ref or self.ckpt_path is not None:
            return None
        run_id, _ = split_alias(ref)
        if not is_run_id(run_id):
            return None
        wandb_cfg = self.root_cfg.wandb
        return f"{wandb_cfg.entity}/{wandb_cfg.project}/{run_id}"

    def _inherit_algorithm(self):
        from ..utils.ckpt_utils import fetch_run_config
        from ..utils.wandb import update_run_config

        run_path = self._source_run()
        if run_path is None:
            return
        try:
            stored = fetch_run_config(run_path).algorithm
        except Exception as err:  # noqa: BLE001 - wandb raises many flavors
            print(f"WARNING: could not fetch the stored config of {run_path} ({err}); "
                  f"using the locally composed algorithm config instead")
            return

        with open_dict(self.root_cfg):
            self.root_cfg.algorithm = OmegaConf.merge(stored, self.root_cfg.algorithm)
        print(f"init_from {run_path}: this algorithm config is a delta on that run's")
        update_run_config({"algorithm": OmegaConf.to_container(self.root_cfg.algorithm,
                                                              resolve=True)})

    def _init_weights(self, algo):
        from ..utils.checkpoint import load_pretrained_weights
        from ..utils.ckpt_utils import download_latest_checkpoint, split_alias

        ref = self.cfg.get("init_from")
        if not ref:
            return
        if self.ckpt_path is not None:
            print(f"resuming from {self.ckpt_path}: ignoring init_from={ref}")
            return

        run_path = self._source_run()
        if run_path is None:
            path = str(ref)
        else:
            # its own download dir: main.py has already resolved a checkpoint into
            # outputs/downloaded, and each download wipes the dir it writes to
            path = download_latest_checkpoint(run_path, Path("outputs/downloaded-init-from"),
                                              alias=split_alias(ref)[1])
        loaded, kept = load_pretrained_weights(algo, path)
        print(f"init_from {ref}: loaded {', '.join(loaded)}"
              + (f"; kept the init of {', '.join(kept)}" if kept else ""))
