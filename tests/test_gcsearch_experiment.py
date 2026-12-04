"""gcsearch through main.py: its run configs compose, each task names what it reads from the
env, and a task is refused on an env that lacks it, before anything is built."""

import pathlib

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from thesis.algorithms.gcsearch.build import requirements
from thesis.envs.goal_env import SIMULATOR, env_provides

CONFIG_DIR = pathlib.Path(__file__).resolve().parents[1] / "configs"
RUNS = sorted(p.stem for p in (CONFIG_DIR / "run").glob("gcsearch_*.yaml"))


def _compose(*overrides):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="base", overrides=list(overrides))


@pytest.mark.parametrize("run", RUNS)
def test_each_gcsearch_run_composes_with_its_section(run):
    cfg = _compose(f"run={run}")
    assert set(cfg.experiment.tasks) <= {"collect_expert", "pretrain", "practice", "offline_baseline", "online_baseline"}
    g = OmegaConf.to_container(cfg.gcsearch, resolve=True)
    assert "seed" not in g and "wandb" not in g
    for task in cfg.experiment.tasks:
        need = requirements(g, task)
        assert need <= env_provides(g["env"]), (run, task, need - env_provides(g["env"]))


def test_the_env_swaps_from_the_command_line():
    cfg = _compose("run=gcsearch_pusht", "gcsearch=ocbench_state")
    assert cfg.gcsearch.env.name == "ocbench" and cfg.gcsearch.pretrain.source == "ocbench_npz"


def test_pixel_runs_need_the_cameras_and_proprio():
    g = OmegaConf.to_container(_compose("run=gcsearch_ocbench_pixels").gcsearch, resolve=True)
    need = requirements(g, "practice")
    assert {"observation.state", "observation.images.front"} <= need
    assert env_provides({**g["env"], "cameras": ["side"]}) >= SIMULATOR
    assert "observation.images.front" not in env_provides({**g["env"], "cameras": ["side"]})


def test_value_judged_practice_needs_no_success_oracle_but_the_baselines_do():
    g = OmegaConf.to_container(_compose("run=gcsearch_pusht").gcsearch, resolve=True)
    g["eval"]["tasks"] = 0
    g["practice"]["goals"] = {"type": "buffer_v"}
    assert "privileged.success" in requirements(g, "online_baseline")
    # practice evaluates on held-out simulator tasks regardless
    assert "privileged.set_state" in requirements(g, "practice")


def test_a_task_is_refused_on_an_env_without_simulator_state(monkeypatch, tmp_path):
    from thesis.experiments import build_experiment

    cfg = _compose("run=gcsearch_pusht", "experiment.tasks=[pretrain]")
    OmegaConf.set_struct(cfg, False)
    cfg.experiment._name = "gcsearch"
    exp = build_experiment(cfg, tmp_path)
    monkeypatch.setattr("thesis.envs.goal_env.env_provides", lambda env_cfg: frozenset({"observation.state"}))
    ran = []
    monkeypatch.setattr("thesis.experiments.gcsearch.pretrain.run", lambda c: ran.append(c), raising=False)
    with pytest.raises(ValueError, match="privileged.state"):
        exp.exec_task("pretrain")
    assert ran == []


def test_the_run_seed_seeds_gcsearch(monkeypatch, tmp_path):
    from thesis.experiments import build_experiment

    cfg = _compose("run=gcsearch_pusht", "seed=7")
    OmegaConf.set_struct(cfg, False)
    cfg.experiment._name = "gcsearch"
    seen = []
    import thesis.experiments.gcsearch.pretrain as pretrain

    monkeypatch.setattr(pretrain, "run", seen.append)
    build_experiment(cfg, tmp_path).exec_task("pretrain")
    assert seen[0]["seed"] == 7 and seen[0]["env"]["name"] == "pusht"
