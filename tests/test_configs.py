"""Every shipped top-level config composes, and the values that must agree across groups
actually do. Composition only -- no models or datasets are built."""

import pathlib
from collections.abc import Mapping

import pytest
from hydra import compose, initialize_config_dir

from thesis.utils.spec import action_entry, parse_index

CONFIG_DIR = pathlib.Path(__file__).resolve().parents[1] / "configs"
# everything runnable is a member of `run/`, composed through `base`; the other
# top-level files are scaffolding
SCAFFOLD = ("base",)
TOP_LEVEL = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if p.stem not in SCAFFOLD)
# subfolders group related runs (`run/<study>/<arm>.yaml`, selected as run=<study>/<arm>)
RUNS = sorted(p.relative_to(CONFIG_DIR / "run").with_suffix("").as_posix()
              for p in (CONFIG_DIR / "run").rglob("*.yaml"))
# every selectable method: a family's `*_common` body and partial mixins (no `name`) are
# composed through the files that select them
ALGORITHMS = sorted(p.stem for p in (CONFIG_DIR / "algorithm").glob("*.yaml")
                    if not p.stem.endswith("_common") and p.stem != "dims_b601")


def _compose(param):
    """Compose one config the way `main.py` would.

    `base` derives `name` from the chosen run through the `hydra:` resolver, which reads a
    HydraConfig the runtime sets and plain composition does not -- so this sets one from the
    composed `hydra` node, then drops that node to leave an ordinary run config.
    """
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import open_dict

    name, run = param
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(
            config_name=name,
            overrides=[f"run={run}"] if run else [],
            return_hydra_config=True,
        )
    HydraConfig.instance().set_config(cfg)
    with open_dict(cfg):
        del cfg["hydra"]
    return cfg


@pytest.fixture(
    scope="module",
    params=[(n, None) for n in TOP_LEVEL] + [("base", r) for r in RUNS],
    ids=[*TOP_LEVEL, *RUNS],
)
def cfg(request):
    return _compose(request.param)


def _algorithm(cfg):
    """The algorithm section, or a skip for the one config shape that has none.

    `run/b601_irl` names no model and no dataset on purpose: it IS the eval, and what is
    being evaluated comes from the run `load=` points at, whose stored config supplies
    both. Nothing about a model can be asserted at composition time because there is no
    model until load time.
    """
    if "algorithm" not in cfg:
        pytest.skip("eval-only config: its algorithm is restored from `load=`")
    return cfg.algorithm


def test_config_composes(cfg):
    assert cfg.experiment.tasks
    if "algorithm" not in cfg:
        # only an eval-only run may arrive without a model; a TRAINING run missing its
        # algorithm group would compose happily here and die on the card
        assert "training" not in cfg.experiment.tasks, (
            "a run with no algorithm group can only be an eval that restores one from "
            f"`load=`, but this one trains: tasks={list(cfg.experiment.tasks)}"
        )
        return
    assert cfg.algorithm.name


def test_execute_len_fits_the_predicted_chunk(cfg):
    """`index` and `execute_len` are two statements of the chunk length: shrinking the
    chunk without the other is an assertion at build time, long after the run starts.
    """
    algorithm = _algorithm(cfg)
    execute_len = algorithm.get("execute_len")
    predict = algorithm.get("predict")
    if execute_len is None or not isinstance(predict, Mapping):
        return
    action = action_entry(predict)
    if action is None:
        return
    spec = algorithm.predict[action[0]]
    # a codec-latent action stream counts latent steps in `index`; `chunk_len`
    # restates the executed-chunk length
    chunk_len = int(spec.get("chunk_len") or len(parse_index(spec["index"])))
    assert 1 <= execute_len <= chunk_len, (
        f"execute_len {execute_len} outside the {chunk_len}-step chunk of '{action[0]}'"
    )


def test_lerobot_policies_get_their_normalization_from_the_dataset(cfg):
    """A lerobot policy has no Normalize layers of its own -- lerobot keeps them in the
    processor pipelines, which this repo's wrapper does not build. So the data layer is the
    only thing normalizing these arms, and turning it off there leaves the run training in
    raw units: silent in the loss, and fatal for diffusion, whose sampler clips every
    denoising step to [-1, 1].
    """
    algorithm = _algorithm(cfg)
    if algorithm.get("name") != "lerobot_policy":
        return
    normalize = cfg.dataset.get("normalize")
    assert normalize, (
        f"{cfg.dataset.repo_id} feeds a lerobot policy with `normalize:` off, so nothing "
        f"normalizes it"
    )
    keys = set(normalize["keys"])
    wanted = {"action"} | {
        name for name in algorithm.conditioning if not name.startswith("observation.images.")
    }
    assert wanted <= keys, f"unnormalized: {sorted(wanted - keys)}"


def test_effective_batch_is_a_positive_int(cfg):
    effective_batch = cfg.experiment.get("effective_batch")
    assert effective_batch is None or int(effective_batch) > 0


@pytest.mark.parametrize("name", ALGORITHMS)
def test_every_method_composes_complete(name):
    """A method selected on its own leaves no `???` unfilled: an env file, a dims mixin or
    the method itself states every required value. With few run files, this is what keeps
    each method config from rotting."""
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="base", overrides=[f"algorithm={name}"])
    assert cfg.algorithm.get("name"), f"algorithm/{name} names no model"

    def unfilled(node, path):
        container = OmegaConf.to_container(node, resolve=False)
        items = container.items() if isinstance(container, dict) else enumerate(container)
        for key, value in items:
            if value == "???":
                yield f"{path}{key}"
            elif isinstance(value, (dict, list)):
                yield from unfilled(OmegaConf.create(value), f"{path}{key}.")

    assert not list(unfilled(cfg.algorithm, "")), (
        f"algorithm/{name} leaves {list(unfilled(cfg.algorithm, ''))} unfilled")
